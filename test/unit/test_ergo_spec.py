# SPDX-License-Identifier: Apache-2.0
"""Admission for Ergo: raw pointers passed to the kernel must match its ABI."""

from types import SimpleNamespace as NS

import pytest
import torch
from sglang.kernels.plugin_kernels.amd import spec as registry

import sgl_amd_mono
from sgl_amd_mono.ergo import spec
from sgl_amd_mono.ergo.gfx950 import layout as L


def test_registration_and_verify_buckets():
    sgl_amd_mono.register_specs()
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND,
        architectures=["ErgoForCausalLM"],
        model_type="ergo",
        isa="gfx950",
    )
    assert found is spec.SPEC, why
    sizes = found.widths("gfx950")
    assert [bs for bs in range(1, 8) if bs * 7 in sizes] == [1, 2]
    assert [bs for bs in range(1, 8) if bs * 9 in sizes] == [1]


def _model(tp):
    def tensor(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, device="meta", dtype=dtype)

    def weight(*shape):
        return NS(weight=tensor(*shape))

    ne = L.local(tp)
    h, inter = L.HIDDEN, L.INTER
    ex = NS(
        packed=object(),
        w13_weight=tensor(ne, inter, h // 2, dtype=torch.uint8),
        w13_weight_scale=tensor(ne, inter, h // 32, dtype=torch.uint8),
        w2_weight=tensor(ne, h, inter // 2, dtype=torch.uint8),
        w2_weight_scale=tensor(ne, h, inter // 32, dtype=torch.uint8),
    )
    ff = NS(
        attn_tp_rank=1,
        attn_tp_size=tp,
        first_local_expert_id=ne,
        end_local_expert_id=2 * ne,
        shard_shared_expert=True,
        allreduce_ep=True,
        experts=ex,
        shared_up_proj=weight(L.si(tp), h),
        shared_down_proj=weight(h, L.si(tp)),
        gate_kernel=tensor(L.EXPERTS, h),
        router_bias=tensor(L.EXPERTS, dtype=torch.float32),
    )
    attn = NS(
        wo=weight(h, L.core(tp)),
        wqkv=weight(L.qkv_rows(tp), h),
        rotary_emb=NS(cos_sin_cache=tensor(1024, L.HEAD_DIM, dtype=torch.float32)),
    )
    return NS(model=NS(layers=[None] + [NS(feed_forward=ff, attention=attn)] * 63))


@pytest.mark.parametrize("tp", [4, 8])
def test_loaded_experts(tp):
    model = _model(tp)
    cfg = NS(
        tp_size=tp,
        ep_size=tp,
        shared_experts_tp_size=tp,
        speculative_dspark_block_size=6,
    )
    assert spec.SPEC.config_disable_reasons(cfg, None) == []

    def reasons():
        return spec.SPEC.model_disable_reasons(model, None, {})

    assert reasons() == []
    cfg.ep_size = 1
    cfg.speculative_dspark_block_size = 5
    failures = spec.SPEC.config_disable_reasons(cfg, None)
    assert len(failures) == 2
    assert "DSpark" in failures[1]
    block = model.model.layers[1]
    ff = block.feed_forward
    ff.shard_shared_expert = False
    assert "shared TP" in reasons()[0]
    ff.shard_shared_expert = True
    ff.first_local_expert_id += 1
    assert "contiguous" in reasons()[0]
    ff.first_local_expert_id -= 1
    ff.gate_kernel = ff.gate_kernel.float()
    assert "router" in reasons()[0]
    ff.gate_kernel = ff.gate_kernel.bfloat16()
    ff.experts.w2_weight_scale = ff.experts.w2_weight_scale.reshape(
        L.local(tp) * L.HIDDEN, L.INTER // 32
    )
    assert reasons() == []
    ff.experts.w2_weight_scale = ff.experts.w2_weight_scale[1:]
    assert "MXFP4" in reasons()[0]
    block.feed_forward = _model(tp).model.layers[1].feed_forward
    block.attention.wo.weight = block.attention.wo.weight.t()
    assert "projections" in reasons()[0]
    block.attention.wo.weight = block.attention.wo.weight.t()
    table = block.attention.rotary_emb
    table.cos_sin_cache = table.cos_sin_cache.bfloat16()
    assert "RoPE" in reasons()[0]
    model.model.layers.pop()
    assert "decoder" in reasons()[0]
