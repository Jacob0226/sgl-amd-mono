# SPDX-License-Identifier: Apache-2.0
"""Admission unit tests for the Ergo 5-layer Qwen3 DSpark draft monokernel."""

from types import SimpleNamespace as NS

import torch
from sglang.kernels.plugin_kernels.amd import spec as registry

import sgl_amd_mono
from sgl_amd_mono.ergo import draft
from sgl_amd_mono.ergo.gfx950 import draft_layer as DK
from sgl_amd_mono.ergo.gfx950 import layout as L


def test_draft_registration():
    sgl_amd_mono.register_specs()
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND,
        architectures=["DSparkDraftModel"],
        model_type="qwen3",
        isa="gfx950",
    )
    assert found is draft.SPEC, why
    assert found.widths("gfx950") == (6, 8, 12, 16)


def _draft_model():
    def t(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, device="meta", dtype=dtype)

    def w(*shape):
        return NS(weight=t(*shape))

    tp = DK.DRAFT_TP
    layer = NS(
        attention_conv=None,
        mlp_conv=None,
        post_self_attn_layernorm=None,
        post_feedforward_layernorm=None,
        input_layernorm=w(DK.H),
        post_attention_layernorm=w(DK.H),
        self_attn=NS(
            attention_sink_bias=None,
            v_scale=None,
            qkv_proj=w(L.qkv_rows(tp), DK.H),
            o_proj=w(DK.H, L.core(tp)),
            q_norm=w(DK.D),
            k_norm=w(DK.D),
            rotary_emb=NS(
                cos_sin_cache=t(1024, DK.D, dtype=torch.float32),
                is_neox_style=True,
            ),
        ),
        mlp=NS(
            gate_up_proj=w(2 * DK.DRAFT_I_LOCAL, DK.H),
            down_proj=w(DK.H, DK.DRAFT_I_LOCAL),
        ),
    )
    return NS(use_hc=False, norm=w(DK.H), layers=[layer] * 5)


def test_draft_admission_and_rejections():
    cfg = NS(tp_size=8, speculative_dspark_block_size=6)
    assert draft.SPEC.config_disable_reasons(cfg, None) == []
    assert (
        len(
            draft.SPEC.config_disable_reasons(
                NS(tp_size=4, speculative_dspark_block_size=6), None
            )
        )
        == 1
    )
    assert (
        len(
            draft.SPEC.config_disable_reasons(
                NS(tp_size=8, speculative_dspark_block_size=5), None
            )
        )
        == 1
    )

    m = _draft_model()
    assert draft.SPEC.model_disable_reasons(m, None, {}) == []

    m.use_hc = True
    assert "hyperconnections" in draft.SPEC.model_disable_reasons(m, None, {})[0]
    m.use_hc = False

    m.layers[0].attention_conv = object()
    assert "grouped conv" in draft.SPEC.model_disable_reasons(m, None, {})[0]
    m.layers[0].attention_conv = None

    m.layers[0].self_attn.rotary_emb.is_neox_style = False
    assert "neox RoPE" in draft.SPEC.model_disable_reasons(m, None, {})[0]
    m.layers[0].self_attn.rotary_emb.is_neox_style = True

    m.layers.pop()
    assert "5 layers" in draft.SPEC.model_disable_reasons(m, None, {})[0]
