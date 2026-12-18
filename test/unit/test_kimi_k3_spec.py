"""The Kimi-K3 gfx950 monokernel spec on CPU (RFC #43949): the layers its forward
covers on the Kimi-K3 layer structure, its registry entry, its per-output bounds
and its config refusal reasons. SGLang checks its declared requirements, the same
way for every spec."""

from types import SimpleNamespace

import pytest

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry

import sgl_amd_mono
from sgl_amd_mono.kimi_k3 import HF_CONFIG, LINEAR_ATTN_CONFIG, MAX_BLOCKS, MAX_ROWS
from sgl_amd_mono.kimi_k3 import spec as k3

# Kimi-K3's layer structure (its config.json): 93 layers, a dense layer 0, then
# the KDA / full-attention cadence. Every layer past the dense one runs a MoE.
FULL_ATTN = list(range(4, 93, 4))
KDA = [i for i in range(1, 93) if i not in FULL_ATTN]
TEXT = SimpleNamespace(
    num_hidden_layers=93,
    attn_res_block_size=12,
    activation_situ_beta=4.0, activation_situ_linear_beta=25.0,
    linear_attn_config={**LINEAR_ATTN_CONFIG, "full_attn_layers": FULL_ATTN + [93],
                        "kda_layers": KDA},
    **HF_CONFIG,
)  # fmt: skip
K3 = SimpleNamespace(
    model_type="kimi_k3",
    architectures=["KimiK3ForConditionalGeneration"],
    text_config=TEXT,
)


def test_plain_decode_does_not_pack_k1_weights(monkeypatch):
    from sglang.srt import runtime_context

    from sgl_amd_mono.kimi_k3.gfx950 import k1

    monkeypatch.setattr(
        runtime_context, "get_spec", lambda: SimpleNamespace(speculative_algorithm=None)
    )
    attn = SimpleNamespace(qkv_conv1d=object())
    assert k1.build(SimpleNamespace(self_attn=attn), 1, 1) is None
    assert not hasattr(attn, "_sgl_amd_mono_k1_tiled")


@pytest.mark.parametrize(
    "k1, state, mla, fold",
    [
        (None, None, None, False),
        (1, None, None, False),
        (1, {}, None, True),
        (None, None, 1, True),
    ],
)
def test_dense_prefix_only_folds_for_a_launch_that_needs_a_written_stream(
    monkeypatch, k1, state, mla, fold
):
    import sys

    import torch

    # Exercise the hand-off without importing SGLang's server and vision stack.
    owed = object()
    batch = SimpleNamespace(pending=owed)
    written = torch.tensor([7.0])

    def finish(out, forward_batch):
        assert out is owed and forward_batch.pending is owed
        forward_batch.pending = None
        return written

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.layer_boundary.residual.batch",
        SimpleNamespace(fold=finish, set_written=None),
    )
    model = k3._Built.__new__(k3._Built)
    model.backbone = SimpleNamespace(layers=[lambda **kw: owed])
    model._positions = None
    model._plan = SimpleNamespace(key=SimpleNamespace(rows=1))
    model._by_width = {1: {1: SimpleNamespace(k1=k1, mla=mla)}}
    model._k1_state = state
    out = model._layer(0, None, batch, None)
    assert out is (written if fold else owed)
    assert batch.pending is (None if fold else owed)


def test_the_forward_covers_every_moe_layer():
    # the dense layer 0 keeps the model's own forward; every other layer is a
    # MoE layer and takes the launch
    assert k3._covered_layers(K3) == list(range(1, 93))


def test_coverage_is_not_an_attention_kind():
    # The launch starts after the attention, so both kinds are covered. A spec
    # that declared only the KDA layers would still serve and still be correct,
    # just slower -- which is why this is pinned.
    covered = set(k3._covered_layers(K3))
    assert set(KDA) <= covered and set(FULL_ATTN) <= covered
    assert len(covered) == 92


def test_the_dense_prefix_and_the_moe_cadence_are_read_from_the_config():
    dense = SimpleNamespace(**{**vars(TEXT), "first_k_dense_replace": 4})
    assert k3._covered_layers(SimpleNamespace(text_config=dense)) == list(range(4, 93))
    every_other = SimpleNamespace(**{**vars(TEXT), "moe_layer_freq": 2})
    assert k3._covered_layers(SimpleNamespace(text_config=every_other)) == list(
        range(2, 93, 2)
    )


def test_the_plugin_registers_the_spec():
    # what SGLang's load_plugins() runs, from the sglang.srt.plugins entry point
    sgl_amd_mono.register_specs()
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND,
        architectures=["KimiK3ForConditionalGeneration"],
        isa="gfx950",
    )
    assert found is k3.SPEC, why


def test_the_spec_is_tp8_and_covers_narrow_and_wide_rows():
    from sgl_amd_mono.kimi_k31 import wide

    limits = k3.SPEC.devices["gfx950"]
    assert limits.tp_sizes == (8,)
    assert limits.widths[:MAX_ROWS] == tuple(range(1, MAX_ROWS + 1))
    if k3.WIDE:
        assert limits.widths[MAX_ROWS:] == wide.wide_widths(use_env=False)
    else:
        assert limits.widths == tuple(range(1, MAX_ROWS + 1))


def test_the_shapes_are_checked_on_the_text_config():
    # The architecture names the VLM wrapper, whose top-level config carries
    # none of the shapes, so requires.hf_config cannot reach them.
    assert "hidden_size" not in k3.SPEC.requires.hf_config
    assert k3.SPEC.requires.hf_config == {"model_type": "kimi_k3"}
    wrong = SimpleNamespace(**{**vars(TEXT), "num_experts_per_token": 8})
    reasons = k3._config_disable_reasons(None, SimpleNamespace(text_config=wrong))
    assert any("num_experts_per_token" in r for r in reasons), reasons


def test_a_block_size_past_the_launch_is_refused():
    # The bank rows a layer's seam reads grow with the layer index; at block
    # size 12 the last layer reads exactly MAX_BLOCKS of them.
    tight = SimpleNamespace(**{**vars(TEXT), "attn_res_block_size": 8})
    reasons = k3._config_disable_reasons(None, SimpleNamespace(text_config=tight))
    assert any("attention-residual blocks" in r for r in reasons), reasons
    ok = k3._config_disable_reasons(None, K3)
    assert not any("attention-residual blocks" in r for r in ok), ok


def test_the_bounds_name_the_launches_and_their_outputs():
    for name in ("k2.prefix.cosine", "k2.x.cosine", "k2.out.cosine", "moe.out.cosine"):
        assert 0.0 < k3.SPEC.numerics.bound(name) <= 1.0
    with pytest.raises(KeyError):
        k3.SPEC.numerics.bound("k2.nothing.cosine")


def test_the_build_needs_a_real_model():
    with pytest.raises((AttributeError, TypeError)):
        k3.SPEC.build(None, K3, None)


def test_max_blocks_matches_the_reference_config():
    # layer 92 at block size 12 reads 8 blocks: cdiv(92, 12) = 8, and 92 is not
    # a block-write layer. The launch is built for exactly that many.
    last = max(k3._covered_layers(K3))
    block = TEXT.attn_res_block_size
    assert -(-last // block) + int(last % block == 0) == MAX_BLOCKS


def _fake_layer(*, gate=True, kda=False, o_proj=None, ri=384, act="situ"):
    """A covered layer as model_disable_reasons reads it, everything passing."""
    import torch

    def lin(*shape):
        return SimpleNamespace(
            weight=torch.zeros(*shape, dtype=torch.bfloat16), bias=None
        )

    attn = SimpleNamespace(
        o_proj=o_proj or lin(HF_CONFIG["hidden_size"], 1536),
        forward_pre_o_proj=lambda **kw: None,
    )
    if not kda:  # only the MLA layers carry the gate
        attn.use_output_gate = gate
    e, lat = HF_CONFIG["num_experts"], HF_CONFIG["routed_expert_hidden_size"]
    experts = SimpleNamespace(
        w13_weight=SimpleNamespace(is_shuffled=True, shape=(e, 2 * ri, lat // 2)),
        w2_weight=SimpleNamespace(is_shuffled=True, shape=(e, lat, ri // 2)),
        moe_runner_config=SimpleNamespace(activation=act),
    )
    up = SimpleNamespace(
        weight=torch.zeros(HF_CONFIG["hidden_size"], 8, dtype=torch.bfloat16)
    )
    return SimpleNamespace(
        self_attn=attn,
        mlp=SimpleNamespace(
            use_latent_moe=True,
            routed_expert_norm=object(),
            routed_expert_up_proj=up,
            experts=experts,
        ),
        use_attn_residuals=True,
        _sp_moe=False,
        all_reduce_fusion=False,
    )


def _reasons(monkeypatch, layer):
    from sglang.srt.layers import dp_attention
    from sglang.srt.utils import common

    # where spec.py imports it from (common: SGLang before sgl-project/sglang#48781)
    source = dp_attention if hasattr(dp_attention, "require_mlp_sync") else common
    monkeypatch.setattr(source, "require_mlp_sync", lambda: False)
    model = SimpleNamespace(model=SimpleNamespace(layers={i: layer for i in range(93)}))
    return k3._model_disable_reasons(model, K3, {})


def test_require_mlp_sync_is_read_from_utils_common_on_an_older_sglang(monkeypatch):
    # Before sgl-project/sglang#48781 SGLang defines it in srt/utils/common.py and
    # not in dp_attention; the checks must still run there, and still refuse.
    from sglang.srt.layers import dp_attention
    from sglang.srt.utils import common

    monkeypatch.delattr(dp_attention, "require_mlp_sync", raising=False)
    model = SimpleNamespace(
        model=SimpleNamespace(layers={i: _fake_layer() for i in range(93)})
    )
    for on in (False, True):
        monkeypatch.setattr(common, "require_mlp_sync", lambda on=on: on, raising=False)
        reasons = k3._model_disable_reasons(model, K3, {})
        assert reasons == (["mlp-sync padding is on"] if on else []), reasons


def test_a_covered_layer_passes(monkeypatch):
    assert _reasons(monkeypatch, _fake_layer()) == []
    assert _reasons(monkeypatch, _fake_layer(kda=True)) == []


def test_an_mla_layer_without_the_output_gate_is_refused(monkeypatch):
    # hasattr(attn, "forward_pre_o_proj") is true for both attention classes,
    # so it cannot carry this: for MLA the split rides on the gate's wrapper.
    reasons = _reasons(monkeypatch, _fake_layer(gate=False))
    assert any("output gate" in r for r in reasons), reasons


# o_proj as SGLang leaves a Quark per-channel FP8 one: the [out, in]
# storage transposed for its GEMM, an fp32 scale a row.
def _fp8_o_proj(*, quark=True, dynamic=True):
    import torch
    from sglang.srt.layers.quantization.quark.schemes import QuarkW8A8Fp8

    hidden = HF_CONFIG["hidden_size"]
    scheme = QuarkW8A8Fp8(
        {"qscheme": "per_channel"}, {"qscheme": "per_channel", "is_dynamic": dynamic}
    )
    return SimpleNamespace(
        weight=torch.zeros(hidden, 1536, dtype=torch.float8_e4m3fn).t(),
        weight_scale=torch.ones(hidden, 1, dtype=torch.float32),
        scheme=scheme if quark else object(),
        bias=None,
    )


def test_a_quark_fp8_o_proj_passes(monkeypatch):
    assert _reasons(monkeypatch, _fake_layer(o_proj=_fp8_o_proj())) == []


def test_a_static_input_fp8_o_proj_is_refused(monkeypatch):
    """A Quark FP8 o_proj with a static input scale must not be served: the launch
    skips that scale's clipping and rounding of the activation."""
    reasons = _reasons(monkeypatch, _fake_layer(o_proj=_fp8_o_proj(dynamic=False)))
    assert any("quantizes its input statically" in r for r in reasons), reasons


def test_an_fp8_o_proj_outside_quark_is_refused(monkeypatch):
    reasons = _reasons(monkeypatch, _fake_layer(o_proj=_fp8_o_proj(quark=False)))
    assert any("Quark per-channel FP8" in r for r in reasons), reasons


@pytest.mark.parametrize("shuffled", [True, False])
def test_the_fp8_o_proj_layout_is_the_one_sglang_chose(monkeypatch, shuffled):
    # SGLang preshuffles the FP8 weight exactly when its own predicate says so;
    # the launch must read the same layout, or it reads the bytes in a wrong order.
    import sglang.srt.layers.quantization.fp8_utils as fp8_utils

    from sgl_amd_mono.kimi_k3.gfx950.stages import oproj

    monkeypatch.setattr(fp8_utils, "use_aiter_bpreshuffle_gemm", lambda n: shuffled)
    fmt, storage, scale = k3._o_proj_operands(_fp8_o_proj())
    assert fmt == (oproj.O_FP8_SHUFFLED if shuffled else oproj.O_FP8)
    assert storage.is_contiguous() and tuple(storage.shape) == (
        HF_CONFIG["hidden_size"],
        1536,
    )
    assert tuple(scale.shape) == (HF_CONFIG["hidden_size"],)


@pytest.mark.parametrize("shuffled", [True, False])
def test_the_fp8_kda_in_proj_layout_is_the_one_sglang_chose(monkeypatch, shuffled):
    # SGLang's merged Quark FP8 KDA in-projection is fused_qkvg_proj's own weight,
    # padded to 6336 rows, with f_b kept as a bf16 copy. K1 must read the layout
    # SGLang stored, and that copy of f_b rather than the FP8 f_b_proj.
    import sglang.srt.layers.quantization.fp8_utils as fp8_utils
    import torch
    from sglang.srt.layers.quantization.quark.schemes import QuarkW8A8Fp8

    from sgl_amd_mono.kimi_k3.gfx950 import k1
    from sgl_amd_mono.kimi_k3.gfx950.attention import kda

    monkeypatch.setattr(fp8_utils, "use_aiter_bpreshuffle_gemm", lambda n: shuffled)
    rows = 6336
    attn = SimpleNamespace(
        use_full_rank_gate=True,
        _qkvgbfa_in_qkvg_proj=True,
        fused_qkvg_proj=SimpleNamespace(
            weight=torch.zeros(rows, kda.HIDDEN, dtype=torch.float8_e4m3fn).t(),
            weight_scale=torch.ones(rows, 1, dtype=torch.float32),
            scheme=QuarkW8A8Fp8(
                {"qscheme": "per_channel"},
                {"qscheme": "per_channel", "is_dynamic": True},
            ),
        ),
        _bfa_f_b_w=torch.zeros(kda.PROJ, kda.HD, dtype=torch.bfloat16),
    )
    fmt, w_in, scale, w_in_fab, w_fb = k1._in_proj_operands(attn)
    assert w_in_fab is None
    assert fmt == (kda.W_FP8_SHUFFLED if shuffled else kda.W_FP8)
    assert tuple(w_in.shape) == (rows, kda.HIDDEN) and w_in.is_contiguous()
    assert tuple(scale.shape) == (rows,)
    assert w_fb is attn._bfa_f_b_w


def test_k1_takes_a_bf16_or_fp32_state_only():
    # K1 builds for the state SGLang allocates, which --mamba-ssm-dtype reaches
    # through SGLANG_MAMBA_SSM_DTYPE; an env-only setting must pick the same variant.
    from sglang.srt.environ import envs

    from sgl_amd_mono.kimi_k3.gfx950 import k1

    with envs.SGLANG_MAMBA_SSM_DTYPE.override("bfloat16"):
        assert k1._state_config() == (True, [])
    with envs.SGLANG_MAMBA_SSM_DTYPE.override("float32"):
        assert k1._state_config() == (False, [])
    with envs.SGLANG_MAMBA_SSM_DTYPE.override("float16"):
        assert "float32 or bfloat16" in k1._state_config()[1][0]


def test_padded_experts_are_refused(monkeypatch):
    # Without SGLANG_OPT_HIP_K3_AITER the intermediate is padded to 512.
    reasons = _reasons(monkeypatch, _fake_layer(ri=512))
    assert any("padded intermediate" in r for r in reasons), reasons


def test_the_separated_a4w4_expert_layout_is_not_refused(monkeypatch):
    # AITER_SITUV2_A4W4's preshuffle is byte for byte the launch's gate_up=False one.
    monkeypatch.setenv("AITER_SITUV2_A4W4", "1")
    monkeypatch.setenv("AITER_SITUV2_A8W4", "0")
    monkeypatch.setattr(k3, "_k3_aiter_opt", lambda: True)
    reasons = k3._config_disable_reasons(None, K3)
    assert not any("interleaved" in r or "K3_AITER" in r for r in reasons), reasons
    # and the launch is built for that separated layout, A8W4 for the interleaved one
    moe = SimpleNamespace(
        experts=SimpleNamespace(moe_runner_config=SimpleNamespace(activation="situ"))
    )
    assert k3._gu_interleaved(moe) is False
    monkeypatch.setenv("AITER_SITUV2_A8W4", "1")
    assert k3._gu_interleaved(moe) is True


def test_a_situ_the_launch_does_not_compute_is_refused(monkeypatch):
    """K2 computes SiTU with fixed (beta, linear_beta); a config with other values,
    here under the A4W4 layout, must not reach the launch."""
    monkeypatch.setenv("AITER_SITUV2_A4W4", "1")
    monkeypatch.setenv("AITER_SITUV2_A8W4", "0")
    monkeypatch.setattr(k3, "_k3_aiter_opt", lambda: True)
    text = SimpleNamespace(**{**vars(TEXT), "activation_situ_beta": 2.0})
    hf = SimpleNamespace(**{**vars(K3), "text_config": text})
    reasons = k3._config_disable_reasons(None, hf)
    assert any("SiTU (beta, linear_beta)" in r for r in reasons), reasons
    assert not any("SiTU" in r for r in k3._config_disable_reasons(None, K3))


def test_the_k3_aiter_switch_is_read_under_either_name(monkeypatch):
    """The launch needs the K3 AITER switch whether SGLang reads it through its Envs
    field or, before that field existed, through SGLANG_AITER_K3_OPT."""
    from types import SimpleNamespace

    import sglang.srt.environ as environ

    def blocked():
        return any("K3_AITER" in r for r in k3._config_disable_reasons(None, K3))

    monkeypatch.delenv("SGLANG_AITER_K3_OPT", raising=False)
    monkeypatch.setattr(environ, "envs", SimpleNamespace())
    assert blocked()
    monkeypatch.setenv("SGLANG_AITER_K3_OPT", "1")
    assert not blocked()

    monkeypatch.delenv("SGLANG_AITER_K3_OPT")
    for on in (False, True):
        field = SimpleNamespace(get=lambda on=on: on)
        monkeypatch.setattr(
            environ, "envs", SimpleNamespace(SGLANG_OPT_HIP_K3_AITER=field)
        )
        assert blocked() is not on


def test_the_guard_flags_sit_past_every_width(monkeypatch):
    """Every width reads the guard flags at the same offset.

    The runner allocates one peer buffer for all the widths and puts the flags
    after the data. A launch that derived the offset from its own width wrote
    its flags inside the data region of a wider launch. Two widths in one run
    then disagreed on where the flags are, and the narrower one read live data
    as an error word.
    """
    from sgl_amd_mono.kimi_k3.gfx950 import layer
    from sgl_amd_mono.kimi_k3.gfx950.stages import moe

    off = layer.flags_offset()
    for width in range(1, MAX_ROWS + 1):
        assert layer.peer_bytes(width) <= off, width
        assert moe.peer_bytes(width) <= off, width
    # the widest launch ends exactly there: a larger offset wastes a peer page
    assert off == max(layer.peer_bytes(MAX_ROWS), moe.peer_bytes(MAX_ROWS))


def test_experts_with_another_activation_are_refused(monkeypatch):
    """K2 computes SiTU; a SiLU MoE with otherwise valid shapes must not be served,
    whichever expert layout AITER's switches select."""
    reasons = _reasons(monkeypatch, _fake_layer(act="silu"))
    assert any("not SiTU" in r for r in reasons), reasons


def test_k1_declines_a_request_scoped_replayssm_ring(monkeypatch):
    """A request-indexed ReplaySSM ring (sgl-project/sglang#44718) must fall back to
    SGLang before K1 stages anything: K1 writes the ring by slot."""
    import torch
    from sglang.srt.model_executor import forward_context

    from sgl_amd_mono.kimi_k3.gfx950 import k1

    def run(request_ring):
        cache = SimpleNamespace(
            intermediate_ssm=None,
            intermediate_conv_window=[torch.zeros(1)],
            replayssm_rawv=torch.zeros(1),
        )
        pool = SimpleNamespace(
            mamba_pool=SimpleNamespace(
                mamba_cache=cache, replayssm_request_ring=request_ring
            )
        )
        backend = SimpleNamespace(req_to_token_pool=pool, forward_metadata=object())
        monkeypatch.setattr(
            forward_context,
            "get_attn_backend",
            lambda: SimpleNamespace(linear_attn_backend=backend),
        )
        batch = SimpleNamespace(idx=None, layers=[])
        fb = SimpleNamespace(spec_info=object())
        try:
            out = k1.prepare(batch, fb)
        except Exception:  # past the guard the stub runs out; staging had begun
            out = "staged"
        return out, batch.idx

    assert run(request_ring=True) == (None, None)
    assert run(request_ring=False) != (None, None)


@pytest.mark.parametrize("b_dtype", ["fp8", "bf16"])
def test_split_quark_fp8_in_proj_and_caching(monkeypatch, b_dtype):
    import sglang.srt.layers.quantization.fp8_utils as fp8_utils
    import torch
    from sglang.srt.layers.quantization.quark.schemes import QuarkW8A8Fp8

    from sgl_amd_mono.kimi_k3.gfx950 import k1
    from sgl_amd_mono.kimi_k3.gfx950.attention import kda
    from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt

    raw = torch.randint(0, 256, (32, 128), dtype=torch.uint8).view(torch.float8_e4m3fn)
    sh = wfmt.preshuffle_fp8(raw)
    assert torch.equal(wfmt.unshuffle_fp8(sh).view(torch.uint8), raw.view(torch.uint8))

    monkeypatch.setattr(fp8_utils, "use_aiter_bpreshuffle_gemm", lambda n: n >= 128)
    scheme = QuarkW8A8Fp8(
        {"qscheme": "per_channel"},
        {"qscheme": "per_channel", "is_dynamic": True},
    )

    torch.manual_seed(7)

    def make_fp8(rows, cols):
        raw_q = (torch.randn(rows, cols) * 0.5).clamp(-448, 448).to(torch.float8_e4m3fn)
        sc = (torch.rand(rows, 1) * 0.05 + 0.01).to(torch.float32)
        return SimpleNamespace(
            weight=raw_q.t(),
            weight_scale=sc,
            scheme=scheme,
            _raw=raw_q,
        )

    b_proj = (
        make_fp8(kda.NH, kda.HIDDEN)
        if b_dtype == "fp8"
        else SimpleNamespace(
            weight=torch.randn(kda.NH, kda.HIDDEN, dtype=torch.bfloat16).t(),
            weight_scale=None,
            scheme=scheme,
        )
    )
    attn = SimpleNamespace(
        use_full_rank_gate=True,
        _qkvgbfa_in_qkvg_proj=False,
        _qkvgbfa_layer=None,
        _bfa_f_b_w=None,
        fused_qkvg_proj=make_fp8(kda.FA_0, kda.HIDDEN),
        f_a_proj=make_fp8(kda.HD, kda.HIDDEN),
        b_proj=b_proj,
        f_b_proj=make_fp8(kda.PROJ, kda.HD),
    )
    k1._validate_in_proj_operands(attn)
    assert not hasattr(attn, "_sgl_amd_mono_k1_ops")
    # a bias on any FP8 projection the packing reads is refused (the launch adds none)
    for name in ("fused_qkvg_proj", "f_a_proj"):
        lin = getattr(attn, name)
        biased = SimpleNamespace(
            **{
                **vars(attn),
                name: SimpleNamespace(**{**vars(lin), "bias": torch.zeros(1)}),
            }
        )
        with pytest.raises(ValueError, match="has a bias"):
            k1._validate_in_proj_operands(biased)
    ops1 = k1._in_proj_operands(attn)
    ops2 = k1._in_proj_operands(attn)
    assert ops1 is ops2
    fmt, w_in, scale, w_in_fab, w_fb = ops1
    assert fmt == kda.W_FP8_SHUFFLED
    assert tuple(w_in.shape) == (kda.FA_0, kda.HIDDEN)
    assert tuple(w_in_fab.shape) == (kda.NPROJ - kda.FA_0, kda.HIDDEN)
    assert tuple(scale.shape) == (kda.NPROJ,)
    assert w_fb.dtype == torch.bfloat16 and tuple(w_fb.shape) == (kda.PROJ, kda.HD)
    unshuf_fab = wfmt.unshuffle_fp8(w_in_fab).float() * scale[kda.FA_0 :, None]
    ref_fa = wfmt.unshuffle_fp8(attn.f_a_proj._raw).float() * attn.f_a_proj.weight_scale
    assert torch.allclose(unshuf_fab[: kda.HD], ref_fa, atol=1e-4, rtol=1e-3)
    assert torch.count_nonzero(scale[kda.FA_0 + kda.HD + kda.NH :]) == 0
    assert torch.count_nonzero(unshuf_fab[kda.HD + kda.NH :]) == 0
    # b_proj's rows of the tail: Quark FP8 as stored, or bf16 re-quantized a row at a time
    got_b = unshuf_fab[kda.HD : kda.HD + kda.NH]
    s_b = scale[kda.FA_0 + kda.HD : kda.FA_0 + kda.HD + kda.NH]
    if b_dtype == "fp8":
        ref_b = attn.b_proj._raw.float() * attn.b_proj.weight_scale
        assert torch.equal(s_b, attn.b_proj.weight_scale.view(-1))
        assert torch.allclose(got_b, ref_b, atol=0, rtol=1e-6)
    else:
        ref_b = attn.b_proj.weight.t().float()
        amax = ref_b.abs().amax(dim=1)
        assert torch.allclose(s_b, amax / 448.0, rtol=1e-6)
        # E4M3 keeps 3 mantissa bits: within 1/16 of a value, or a subnormal step
        bound = ref_b.abs() / 16 + (amax / 448.0 * 2.0**-9)[:, None]
        assert bool(((got_b - ref_b).abs() <= bound).all())
    # f_b: the Quark FP8 weight dequantized once to bf16
    ref_fb = wfmt.unshuffle_fp8(attn.f_b_proj._raw).float() * attn.f_b_proj.weight_scale
    assert torch.equal(w_fb, ref_fb.to(torch.bfloat16))


_NO_OFFLOAD = dict(
    enable_lmcache=False,
    enable_flexkv=False,
    disaggregation_decode_enable_offload_kvcache=False,
)
_CFG_DEFAULTS = dict(
    tp_size=8,
    enable_two_batch_overlap=False,
    moe_a2a_backend="none",
    moe_dense_tp_size=None,
    disable_attn_tp_gather=False,
    disable_cuda_graph_padding=False,
    enable_amd_monokernel=True,
    _cuda_graph_config_locked=frozenset(),
)


def test_decode_context_parallel_is_served_on_the_a2a_exchange_only(monkeypatch):
    """DCP8 was validated on the a2a exchange; another backend at DCP8 is refused, one
    reason, while DCP1 (where SGLang resolves the backend to ag_rs) is unaffected.
    Kimi-K3.1's hook takes Kimi-K3's checks, so it refuses it too."""
    from sgl_amd_mono.kimi_k31 import spec as k31

    monkeypatch.setattr(k3, "WIDE", True)
    cfg = dict(
        dcp_size=8,
        dcp_comm_backend="a2a",
        attn_cp_size=1,
        enable_prefill_cp=False,
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        cuda_graph_max_bs_decode=16,
        max_running_requests=16,
        enable_linear_replayssm_spec=True,
        cuda_graph_config=None,
        **_NO_OFFLOAD,
        **_CFG_DEFAULTS,
    )
    base = k3._config_disable_reasons(SimpleNamespace(**cfg), K3)
    assert not any("--dcp-comm-backend" in r for r in base), base
    ag_rs = {**cfg, "dcp_comm_backend": "ag_rs"}
    reasons = k3._config_disable_reasons(SimpleNamespace(**ag_rs), K3)
    backend = [r for r in reasons if "--dcp-comm-backend" in r]
    assert len(backend) == 1 and "--dcp-comm-backend ag_rs" in backend[0], reasons
    assert [r for r in reasons if r not in backend] == base
    dcp1 = SimpleNamespace(**{**ag_rs, "dcp_size": 1})
    assert k3._config_disable_reasons(dcp1, K3) == base
    k31_reasons = k31._config_disable_reasons(SimpleNamespace(**ag_rs), K3)
    assert sum("--dcp-comm-backend ag_rs" in r for r in k31_reasons) == 1, k31_reasons


def test_kv_offload_is_accepted_for_hicache_only(monkeypatch):
    """The spec declares KV_OFFLOAD for HiCache; the other offload paths it admits are
    refused, one reason each, through Kimi-K3's own config hook."""
    monkeypatch.setattr(k3, "WIDE", True)
    cfg = dict(
        dcp_size=8,
        dcp_comm_backend="a2a",
        attn_cp_size=1,
        enable_prefill_cp=False,
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        cuda_graph_max_bs_decode=16,
        max_running_requests=16,
        enable_linear_replayssm_spec=True,
        cuda_graph_config=None,
        **_NO_OFFLOAD,
        **_CFG_DEFAULTS,
    )
    assert k3.Feature.KV_OFFLOAD in k3.SPEC.features
    base = k3._config_disable_reasons(SimpleNamespace(**cfg), K3)
    assert not any("HiCache" in r for r in base), base
    # with the expert padding check satisfied, the real hook accepts a HiCache server
    monkeypatch.setattr(k3, "_k3_aiter_opt", lambda: True)
    monkeypatch.delenv("SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT", raising=False)
    hicache = SimpleNamespace(**cfg, enable_hierarchical_cache=True)
    assert k3._config_disable_reasons(hicache, K3) == []
    for flag in _NO_OFFLOAD:
        reasons = k3._config_disable_reasons(SimpleNamespace(**{**cfg, flag: True}), K3)
        extra = [r for r in reasons if r not in base]
        assert len(extra) == 1 and "only HiCache" in extra[0], (flag, extra)


def test_the_host_only_ring_refusal_follows_the_widths_this_draft_length_serves(
    monkeypatch,
):
    """Kimi-K3 refuses a host-only ring only when a step can reach a wide width at its L:
    with the 128,256,384 override, 12 requests of 8 tokens never do (the first is 15)."""
    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setattr(k3, "_host_only_mamba", lambda: True)
    cfg = SimpleNamespace(
        dcp_size=8,
        dcp_comm_backend="a2a",
        attn_cp_size=1,
        enable_prefill_cp=False,
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=8,
        cuda_graph_max_bs_decode=12,
        max_running_requests=12,
        enable_linear_replayssm_spec=True,
        cuda_graph_config=None,
        **_NO_OFFLOAD,
        **_CFG_DEFAULTS,
    )
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)
    reasons = k3._config_disable_reasons(cfg, K3)
    assert any("request-scoped ReplaySSM" in r for r in reasons), reasons
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", "128,256,384")
    reasons = k3._config_disable_reasons(cfg, K3)
    assert not any("request-scoped ReplaySSM" in r for r in reasons), reasons
    # an eager server routes up to its running cap: 16 requests reach 120 rows
    eager = SimpleNamespace(**{**vars(cfg), "max_running_requests": 16})
    reasons = k3._config_disable_reasons(eager, K3)
    assert any("request-scoped ReplaySSM" in r for r in reasons), reasons


def test_kimi_k31_says_the_host_only_ring_refusal_once(monkeypatch):
    """Kimi-K3's hook refuses a host-only ring on a wide ReplaySSM server and Kimi-K3.1's
    on any server; with both hooks firing the refusal is listed once."""
    from sgl_amd_mono.kimi_k31 import spec as k31

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setattr(k3, "_host_only_mamba", lambda: True)
    monkeypatch.setenv("SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT", "1")
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)
    cfg = SimpleNamespace(
        dcp_size=8,
        dcp_comm_backend="a2a",
        attn_cp_size=1,
        enable_prefill_cp=False,
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        cuda_graph_max_bs_decode=16,
        max_running_requests=16,
        enable_linear_replayssm_spec=True,
        cuda_graph_config=None,
        **_NO_OFFLOAD,
        **_CFG_DEFAULTS,
    )
    assert any("request-scoped" in r for r in k3._config_disable_reasons(cfg, K3))
    reasons = k31._config_disable_reasons(cfg, K3)
    ring = [r for r in reasons if "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT" in r]
    assert len(ring) == 1 and "mamba slot" in ring[0], reasons


def _plain_decode_cfg(**overrides):
    base = dict(
        dcp_size=1,
        attn_cp_size=1,
        enable_prefill_cp=False,
        speculative_algorithm=None,
        speculative_num_draft_tokens=None,
        cuda_graph_max_bs_decode=16,
        max_running_requests=16,
        enable_linear_replayssm_spec=False,
        cuda_graph_config=None,
        **_NO_OFFLOAD,
        **_CFG_DEFAULTS,
    )
    return SimpleNamespace(**{**base, **overrides})


def _install_fresh_hook(monkeypatch, hook_name: str = "handle_monokernel"):
    from sglang.srt.arg_groups import resolution_hooks
    from sglang.srt.kernel_plugins.amd import binding as amd_binding

    sgl_amd_mono.register_specs()
    hooks: dict[str, list] = {}
    monkeypatch.setattr(amd_binding, "device_isa", lambda: "gfx950")
    monkeypatch.setattr(sgl_amd_mono, "_MONOKERNEL_HOOK_INSTALLED", False)
    monkeypatch.setattr(resolution_hooks, "_OVERRIDABLE_HOOKS", frozenset({hook_name}))
    monkeypatch.setattr(resolution_hooks, "_HOOKS", hooks)
    sgl_amd_mono._install_monokernel_resolution_hook()
    return resolution_hooks, hooks


def _fresh_k3_specs():
    import msgspec

    from sgl_amd_mono.kimi_k31 import spec as k31

    fresh_limits = msgspec.structs.replace(
        k3.SPEC.devices["gfx950"], widths=k3._k3_widths()
    )
    k3_spec = msgspec.structs.replace(k3.SPEC, devices={"gfx950": fresh_limits})
    k31_spec = msgspec.structs.replace(k31.SPEC, devices={"gfx950": fresh_limits})
    k31_hf = SimpleNamespace(
        text_config=SimpleNamespace(
            **vars(K3.text_config), dsa_config={"index_topk": 2048}
        )
    )
    return k3_spec, k31_spec, k31_hf


def test_wide_config_falls_back_to_narrow_on_unsupported_draft_length(monkeypatch):
    """Unsupported draft lengths (including plain decode) disable wide on kimi_k3
    for L <= MAX_ROWS and refuse L > MAX_ROWS early at config validation."""
    from sgl_amd_mono.kimi_k31 import wide

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setattr(k3, "_k3_aiter_opt", lambda: True)
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)
    monkeypatch.delenv("SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT", raising=False)

    plain_decode = _plain_decode_cfg()
    assert k3._config_disable_reasons(plain_decode, K3) == []
    assert k3._wide_step_shape(None, None, 16, 16) == (1, False)
    assert k3._wide_step_shape(None, None, 0, 0) == (1, False)
    assert wide.widths_at(1) == ()
    assert k3._wide_build_rows((1, 8, 12, 16), 1) == []

    # Unsupported L <= MAX_ROWS (e.g. L=4) falls back cleanly to narrow widths.
    four = _plain_decode_cfg(
        speculative_algorithm="DSPARK", speculative_num_draft_tokens=4
    )
    assert k3.SPEC.config_disable_reasons(four, K3) == []
    assert k3._wide_step_shape("DSPARK", 4, 16, 16) == (4, False)
    token = sgl_amd_mono._RESOLVING_CFG.set(four)
    try:
        assert k3.SPEC.widths("gfx950") == tuple(range(1, k3.MAX_ROWS + 1))
    finally:
        sgl_amd_mono._RESOLVING_CFG.reset(token)

    # L > MAX_ROWS (e.g. L=10) has neither narrow nor wide widths and refuses early.
    ten = _plain_decode_cfg(
        speculative_algorithm="DSPARK", speculative_num_draft_tokens=10
    )
    reasons_ten = k3._config_disable_reasons(ten, K3)
    assert any("exceeds the narrow limit" in r for r in reasons_ten), reasons_ten
    assert k3._wide_step_shape("DSPARK", 10, 16, 16) == (10, False)
    assert wide.widths_at(10) == ()
    assert k3._wide_build_rows((1, 8, 10, 20), 10) == []

    # WIDE=0 skips wide-only bucket env parsing at L=6, and still refuses L=10.
    monkeypatch.setattr(k3, "WIDE", False)
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", "not_a_bucket")
    six_cfg = _plain_decode_cfg(
        speculative_algorithm="DSPARK", speculative_num_draft_tokens=6
    )
    assert k3.SPEC.config_disable_reasons(six_cfg, K3) == []
    assert any(
        "exceeds the narrow limit" in r for r in k3.SPEC.config_disable_reasons(ten, K3)
    )


def test_locked_decode_capture_sizes_and_attn_tp_gather_refusals(monkeypatch):
    """Locked decode batch sizes must include a routable positive narrow batch, and
    attention-TP gather (mlp-sync padding) is refused early at config validation."""
    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setattr(k3, "_k3_aiter_opt", lambda: True)
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)
    monkeypatch.delenv("SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT", raising=False)

    # Locked [4, 8] at L=4 has no narrow width; unlocked [4, 8] lets SGLang add 1, 2.
    bs_48 = SimpleNamespace(decode=SimpleNamespace(bs=[4, 8], backend="full"))
    unlocked_four = _plain_decode_cfg(
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=4,
        cuda_graph_config=bs_48,
    )
    assert k3.SPEC.config_disable_reasons(unlocked_four, K3) == []
    locked_four = _plain_decode_cfg(
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=4,
        cuda_graph_config=bs_48,
        _cuda_graph_config_locked={("decode", "bs")},
    )
    reasons_locked = k3.SPEC.config_disable_reasons(locked_four, K3)
    assert any("batch size <= 2" in r for r in reasons_locked), reasons_locked

    # Plain decode with max_running_requests=1 and locked bs=[2] clamps to [1].
    locked_two_clamped = _plain_decode_cfg(
        max_running_requests=1,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(bs=[2], backend="full")
        ),
        _cuda_graph_config_locked={("decode", "bs")},
    )
    reasons_clamped = k3.SPEC.config_disable_reasons(locked_two_clamped, K3)
    assert any("batch size <= 1" in r for r in reasons_clamped), reasons_clamped

    # Nonpositive locked batch sizes refuse early at both narrow and wide L.
    for draft_l, bad_bs in ((4, [0, 4]), (6, [0, 1])):
        locked_zero = _plain_decode_cfg(
            speculative_algorithm="DSPARK",
            speculative_num_draft_tokens=draft_l,
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(bs=bad_bs, backend="full")
            ),
            _cuda_graph_config_locked={("decode", "bs")},
        )
        reasons_zero = k3.SPEC.config_disable_reasons(locked_zero, K3)
        assert any("nonpositive" in r for r in reasons_zero), reasons_zero

    # Non-integer locked batch sizes (e.g. JSON [1.5]) must be refused, not truncated via int().
    locked_float = _plain_decode_cfg(
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(bs=[1.5], backend="full")
        ),
        _cuda_graph_config_locked={("decode", "bs")},
    )
    reasons_float = k3.SPEC.config_disable_reasons(locked_float, K3)
    assert any("non-integer" in r for r in reasons_float), reasons_float

    # Attention-TP gathering triggers mlp-sync padding and is refused early.
    gather_cfg = _plain_decode_cfg(
        moe_dense_tp_size=8,
        max_running_requests=7,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(bs=[1, 8], backend="full")
        ),
        _cuda_graph_config_locked={("decode", "bs")},
    )
    assert any(
        "mlp-sync padding is on" in r
        for r in k3.SPEC.config_disable_reasons(gather_cfg, K3)
    )
    assert k3._effective_req_cap(7, graphs_disabled=False, mul_base=2) == 8
    assert k3._effective_req_cap(7, graphs_disabled=False, mul_base=8) == 8
    assert k3._effective_req_cap(7, graphs_disabled=True, mul_base=8) == 7
    assert k3.Feature.TWO_BATCH_OVERLAP not in k3.SPEC.features


def test_spec_widths_scope_resolving_config_over_published_runtime(monkeypatch):
    """handle_monokernel's resolution hook scopes the config being resolved over
    any previously published engine, resets on error, and leaves validation pure."""
    from sgl_amd_mono.kimi_k31 import wide

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setattr(k3, "_k3_aiter_opt", lambda: True)
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)
    monkeypatch.delenv("SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT", raising=False)
    resolution_hooks, _ = _install_fresh_hook(monkeypatch)

    # Simulate Engine 1 already published as plain decode (L=1).
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_spec",
        lambda: SimpleNamespace(
            speculative_algorithm=None, speculative_num_draft_tokens=None
        ),
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_exec",
        lambda: SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=None)),
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(max_running_requests=32),
    )
    k3_spec, k31_spec, k31_hf = _fresh_k3_specs()
    narrow_only = tuple(range(1, k3.MAX_ROWS + 1))
    l6_widths = (*narrow_only, *wide.widths_at(6))
    assert k3_spec.widths("gfx950") == narrow_only

    # Engine 2 has raw L=1 with a resolved override L=6: inside handle_monokernel,
    # resolving_view(engine2) must expose L=6 over published Engine 1, then reset.
    engine2 = _plain_decode_cfg(
        speculative_algorithm="DFLASH",
        speculative_num_draft_tokens=1,
        max_running_requests=None,
        enable_linear_replayssm_spec=True,
        _resolved_overrides=[("draft", {"speculative_num_draft_tokens": 6})],
    )
    seen = []

    def handle_monokernel(sa):
        cfg = sgl_amd_mono.resolving_config()
        assert cfg.speculative_num_draft_tokens == 6
        assert k31_spec.config_disable_reasons(cfg, k31_hf) == []
        seen.append(k31_spec.widths("gfx950"))

    resolution_hooks.run_hook(handle_monokernel, engine2)
    assert seen == [l6_widths]
    assert sgl_amd_mono.resolving_config() is None
    assert k3_spec.widths("gfx950") == narrow_only

    # A rejected probe inside handle_monokernel resets the scope cleanly.
    k31_ten = _plain_decode_cfg(
        speculative_algorithm="DFLASH",
        speculative_num_draft_tokens=10,
        enable_linear_replayssm_spec=True,
    )
    reasons_k31_ten = k31_spec.config_disable_reasons(k31_ten, k31_hf)
    assert len(reasons_k31_ten) == 1 and "not one of" in reasons_k31_ten[0]

    def handle_monokernel_reject(sa):
        assert k3_spec.config_disable_reasons(sgl_amd_mono.resolving_config(), K3) == []
        raise ValueError("tp_size 4 is not one of ['8']")

    handle_monokernel_reject.__name__ = "handle_monokernel"
    with pytest.raises(ValueError, match="tp_size 4"):
        resolution_hooks.run_hook(handle_monokernel_reject, engine2)
    assert sgl_amd_mono.resolving_config() is None
    assert k3_spec.widths("gfx950") == narrow_only


def test_exact_decode_graph_restoration_preserves_prefill_and_other_plugins(
    monkeypatch,
):
    """When CUDA graph padding is disabled for Kimi-K3, undo only the built-in
    hook's decode shrink while preserving later prefill overrides and decode caps."""
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.kernel_plugins.amd.binding import covered_capture_sizes
    from sglang.srt.model_executor.cuda_graph_config import (
        CudaGraphConfig,
        PhaseConfig,
        with_phase,
    )

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", "96")
    resolution_hooks, _ = _install_fresh_hook(monkeypatch)
    k3_spec, _, _ = _fresh_k3_specs()

    orig_graph = CudaGraphConfig(
        decode=PhaseConfig(bs=list(range(1, 13)), max_bs=12, backend="full"),
        prefill=PhaseConfig(backend="full"),
    )
    kimi_mc = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["KimiK3ForConditionalGeneration"])
    )
    nopad_sa = _plain_decode_cfg(
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=8,
        max_running_requests=12,
        disable_cuda_graph_padding=True,
        cuda_graph_config=orig_graph,
        _model_config=kimi_mc,
    )

    def handle_monokernel_nopad(sa):
        cfg = sgl_amd_mono.resolving_config()
        new_bs = covered_capture_sizes(
            widths=k3_spec.widths("gfx950"),
            tokens_per_request=8,
            sizes=list(cfg.cuda_graph_config.decode.bs),
        )
        assert new_bs == [1, 12]
        shrunk = with_phase(
            cfg.cuda_graph_config, "decode", bs=new_bs, max_bs=max(new_bs)
        )
        declare_resolution(sa, "handle_monokernel", cuda_graph_config=shrunk)
        # A later prefill-only declaration must not hide the built-in decode shrink.
        declare_resolution(
            sa,
            "prefill_plugin",
            cuda_graph_config=with_phase(shrunk, "prefill", backend="disabled"),
        )

    handle_monokernel_nopad.__name__ = "handle_monokernel"
    resolution_hooks.run_hook(handle_monokernel_nopad, nopad_sa)
    resolved_graph = resolving_view(nopad_sa).cuda_graph_config
    assert resolved_graph.decode.bs == list(range(1, 13))
    assert resolved_graph.decode.max_bs == 12
    assert resolved_graph.prefill.backend == "disabled"

    # Another plugin capping decode bs/max_bs after handle_monokernel stays intact.
    capped_sa = _plain_decode_cfg(
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=8,
        max_running_requests=12,
        disable_cuda_graph_padding=True,
        cuda_graph_config=orig_graph,
        _model_config=kimi_mc,
    )

    def handle_monokernel_other_cap(sa):
        cfg = sgl_amd_mono.resolving_config()
        k3_spec.widths("gfx950")
        shrunk = with_phase(cfg.cuda_graph_config, "decode", bs=[1, 11, 12], max_bs=12)
        declare_resolution(sa, "handle_monokernel", cuda_graph_config=shrunk)
        declare_resolution(
            sa,
            "other_plugin",
            cuda_graph_config=with_phase(shrunk, "decode", bs=[1, 2, 3, 4], max_bs=4),
        )

    handle_monokernel_other_cap.__name__ = "handle_monokernel"
    resolution_hooks.run_hook(handle_monokernel_other_cap, capped_sa)
    capped_graph = resolving_view(capped_sa).cuda_graph_config
    assert capped_graph.decode.bs == [1, 2, 3, 4]
    assert capped_graph.decode.max_bs == 4

    # With enable_amd_monokernel=False, shrinks stay untouched.
    other_sa = _plain_decode_cfg(
        enable_amd_monokernel=False,
        disable_cuda_graph_padding=True,
        cuda_graph_config=orig_graph,
        _model_config=kimi_mc,
    )

    def handle_monokernel_off(sa):
        cfg = sgl_amd_mono.resolving_config()
        updated = with_phase(cfg.cuda_graph_config, "prefill", backend="disabled")
        updated = with_phase(updated, "decode", bs=[1, 2, 3, 4], max_bs=4)
        declare_resolution(sa, "handle_monokernel", cuda_graph_config=updated)

    handle_monokernel_off.__name__ = "handle_monokernel"
    resolution_hooks.run_hook(handle_monokernel_off, other_sa)
    other_graph = resolving_view(other_sa).cuda_graph_config
    assert other_graph.prefill.backend == "disabled"
    assert other_graph.decode.bs == [1, 2, 3, 4]
    assert other_graph.decode.max_bs == 4


def test_exact_decode_graph_restoration_skips_non_kimi_amd_specs(monkeypatch):
    """Exact-graph restoration is scoped to Kimi-K3/K3.1 and never reintroduces
    graphs that handle_monokernel pruned for other AMD specs like DeepSeek-V4."""
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.kernel_plugins.amd.binding import covered_capture_sizes
    from sglang.srt.model_executor.cuda_graph_config import (
        CudaGraphConfig,
        PhaseConfig,
        with_phase,
    )

    resolution_hooks, _ = _install_fresh_hook(monkeypatch)
    orig_graph = CudaGraphConfig(
        decode=PhaseConfig(bs=list(range(1, 9)), max_bs=8, backend="full"),
        prefill=PhaseConfig(backend="full"),
    )
    k3_spec, _, _ = _fresh_k3_specs()
    dsv4_sa = _plain_decode_cfg(
        max_running_requests=8,
        disable_cuda_graph_padding=True,
        cuda_graph_config=orig_graph,
        _model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
        ),
    )

    def handle_monokernel_dsv4(sa):
        cfg = sgl_amd_mono.resolving_config()
        # Even if an inner diagnostic queries Kimi widths, DeepSeek-V4 stays untouched.
        k3_spec.widths("gfx950")
        # DeepSeek-V4 plain-decode widths (1, 2, 4, 7, 8) omit 3, 5, 6.
        new_bs = covered_capture_sizes(
            widths=(1, 2, 4, 7, 8),
            tokens_per_request=1,
            sizes=list(cfg.cuda_graph_config.decode.bs),
        )
        assert new_bs == [1, 2, 4, 7, 8]
        declare_resolution(
            sa,
            "handle_monokernel",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, "decode", bs=new_bs, max_bs=max(new_bs)
            ),
        )

    handle_monokernel_dsv4.__name__ = "handle_monokernel"
    resolution_hooks.run_hook(handle_monokernel_dsv4, dsv4_sa)
    dsv4_graph = resolving_view(dsv4_sa).cuda_graph_config
    assert dsv4_graph.decode.bs == [1, 2, 4, 7, 8]

    # Mixed architectures where DeepSeek-V4 is selected first must NOT trigger Kimi restoration.
    mixed_arch_sa = _plain_decode_cfg(
        max_running_requests=8,
        disable_cuda_graph_padding=True,
        cuda_graph_config=orig_graph,
        _model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v4",
                architectures=[
                    "DeepseekV4ForCausalLM",
                    "KimiK3ForConditionalGeneration",
                ],
            )
        ),
    )
    resolution_hooks.run_hook(handle_monokernel_dsv4, mixed_arch_sa)
    assert resolving_view(mixed_arch_sa).cuda_graph_config.decode.bs == [1, 2, 4, 7, 8]

    # A separately registered non-Kimi spec cloned from _K3MonoSpec must not match.
    import sys
    import types

    import msgspec

    clone_mod = types.ModuleType("_distinct_k3_clone")
    clone_mod.SPEC = msgspec.structs.replace(k3.SPEC, name=k3.SPEC.name)
    monkeypatch.setitem(sys.modules, "_distinct_k3_clone", clone_mod)
    monkeypatch.setitem(
        registry._REGISTRY[sgl_amd_mono.BACKEND],
        ("DistinctK3CloneModel", None),
        "_distinct_k3_clone:SPEC",
    )
    clone_sa = _plain_decode_cfg(
        max_running_requests=8,
        disable_cuda_graph_padding=True,
        cuda_graph_config=orig_graph,
        _model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DistinctK3CloneModel"])
        ),
    )
    resolution_hooks.run_hook(handle_monokernel_dsv4, clone_sa)
    assert resolving_view(clone_sa).cuda_graph_config.decode.bs == [1, 2, 4, 7, 8]


def test_exact_decode_graph_restoration_preserves_dropped_sizes_when_adding(
    monkeypatch,
):
    """A built-in override that both adds (11) and removes (3) from [1, 3, 12]
    restores the dropped exact batch size 3 while keeping added 11."""
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.kernel_plugins.amd.binding import covered_capture_sizes
    from sglang.srt.model_executor.cuda_graph_config import (
        CudaGraphConfig,
        PhaseConfig,
        with_phase,
    )

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", "96")
    resolution_hooks, _ = _install_fresh_hook(monkeypatch)
    k3_spec, _, _ = _fresh_k3_specs()
    mixed_graph = CudaGraphConfig(
        decode=PhaseConfig(bs=[1, 3, 12], max_bs=12, backend="full"),
        prefill=PhaseConfig(backend="full"),
    )
    mixed_sa = _plain_decode_cfg(
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=8,
        max_running_requests=12,
        disable_cuda_graph_padding=True,
        cuda_graph_config=mixed_graph,
        _model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["KimiK3ForConditionalGeneration"])
        ),
    )

    def handle_monokernel_mixed(sa):
        cfg = sgl_amd_mono.resolving_config()
        new_bs = covered_capture_sizes(
            widths=k3_spec.widths("gfx950"),
            tokens_per_request=8,
            sizes=list(cfg.cuda_graph_config.decode.bs),
        )
        assert new_bs == [1, 12]
        declare_resolution(
            sa,
            "handle_monokernel",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, "decode", bs=new_bs, max_bs=max(new_bs)
            ),
        )

    handle_monokernel_mixed.__name__ = "handle_monokernel"
    resolution_hooks.run_hook(handle_monokernel_mixed, mixed_sa)
    assert resolving_view(mixed_sa).cuda_graph_config.decode.bs == [1, 3, 12]


def test_legacy_handle_amd_monokernel_hook_scopes_and_restores_exact_graphs(
    monkeypatch,
):
    """Legacy SGLang (#46036) registers under handle_amd_monokernel, scopes
    resolving_config(), restores Kimi-K3 exact decode graphs, and register_specs()
    installs exactly one supported hook against unmodified _OVERRIDABLE_HOOKS."""
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.kernel_plugins.amd.binding import covered_capture_sizes
    from sglang.srt.model_executor.cuda_graph_config import (
        CudaGraphConfig,
        PhaseConfig,
        with_phase,
    )

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", "96")
    resolution_hooks, legacy_hooks = _install_fresh_hook(
        monkeypatch, hook_name="handle_amd_monokernel"
    )
    assert len(legacy_hooks.get("handle_amd_monokernel", ())) == 1
    k3_spec, _, _ = _fresh_k3_specs()

    orig_graph = CudaGraphConfig(
        decode=PhaseConfig(bs=list(range(1, 13)), max_bs=12, backend="full"),
        prefill=PhaseConfig(backend="full"),
    )
    legacy_sa = _plain_decode_cfg(
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=8,
        max_running_requests=12,
        disable_cuda_graph_padding=True,
        cuda_graph_config=orig_graph,
        _model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"])
        ),
    )
    seen = []

    def handle_amd_monokernel(sa):
        cfg = sgl_amd_mono.resolving_config()
        seen.append(cfg.speculative_num_draft_tokens)
        new_bs = covered_capture_sizes(
            widths=k3_spec.widths("gfx950"),
            tokens_per_request=8,
            sizes=list(cfg.cuda_graph_config.decode.bs),
        )
        assert new_bs == [1, 12]
        declare_resolution(
            sa,
            "handle_amd_monokernel",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, "decode", bs=new_bs, max_bs=max(new_bs)
            ),
        )

    resolution_hooks.run_hook(handle_amd_monokernel, legacy_sa)
    assert seen == [8]
    assert sgl_amd_mono.resolving_config() is None
    assert resolving_view(legacy_sa).cuda_graph_config.decode.bs == list(range(1, 13))

    # Verify register_specs() against unmodified _OVERRIDABLE_HOOKS installs 1 hook.
    monkeypatch.undo()
    real_hooks: dict[str, list] = {}
    monkeypatch.setattr(sgl_amd_mono, "_MONOKERNEL_HOOK_INSTALLED", False)
    monkeypatch.setattr(resolution_hooks, "_HOOKS", real_hooks)
    sgl_amd_mono.register_specs()
    assert sgl_amd_mono._MONOKERNEL_HOOK_INSTALLED is True
    assert sum(len(v) for v in real_hooks.values()) == 1


def test_wide_buckets_env_validation_and_live_spec_widths(monkeypatch):
    """Live SGLANG_AMD_MONO_K31_WIDE_BUCKETS overrides govern SPEC.widths() directly
    while static DeviceLimits stays env-free and invalid overrides refuse early."""
    from sgl_amd_mono.kimi_k31 import wide

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setattr(k3, "_k3_aiter_opt", lambda: True)
    monkeypatch.delenv("SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT", raising=False)
    k3_spec, _, _ = _fresh_k3_specs()
    narrow_only = tuple(range(1, k3.MAX_ROWS + 1))

    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", "264")
    assert k3._k3_widths() == (*narrow_only, *wide.wide_widths(use_env=False))
    bad_bucket_cfg = _plain_decode_cfg(
        speculative_algorithm="DSPARK", speculative_num_draft_tokens=6
    )
    bad_reasons = k3.SPEC.config_disable_reasons(bad_bucket_cfg, K3)
    assert any("SGLANG_AMD_MONO_K31_WIDE_BUCKETS" in r for r in bad_reasons), (
        bad_reasons
    )
    assert k3.SPEC.config_disable_reasons(_plain_decode_cfg(), K3) == []

    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_spec",
        lambda: SimpleNamespace(
            speculative_algorithm="DSPARK", speculative_num_draft_tokens=6
        ),
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_exec",
        lambda: SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=None)),
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(max_running_requests=12),
    )
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", "288")
    assert tuple(w for w in k3_spec.widths("gfx950") if w > k3.MAX_ROWS) == ()
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", "96")
    assert tuple(w for w in k3_spec.widths("gfx950") if w > k3.MAX_ROWS) == (72,)


def test_host_only_replayssm_config_refusals(monkeypatch):
    """Host-only ReplaySSM refusal respects capture batch sizes, unlocked capture
    alignment up to max(sizes), and eager mode."""
    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setattr(k3, "_host_only_mamba", lambda: True)
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)

    ring_cfg = _plain_decode_cfg(
        dcp_size=8,
        dcp_comm_backend="a2a",
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        enable_linear_replayssm_spec=True,
    )
    reasons_ring = k3._config_disable_reasons(ring_cfg, K3)
    assert any("request-scoped ReplaySSM" in r for r in reasons_ring), reasons_ring

    narrow_ring = _plain_decode_cfg(
        dcp_size=8,
        dcp_comm_backend="a2a",
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        cuda_graph_max_bs_decode=1,
        max_running_requests=1,
        enable_linear_replayssm_spec=True,
    )
    assert not any(
        "request-scoped ReplaySSM" in r
        for r in k3._config_disable_reasons(narrow_ring, K3)
    )

    full_narrow_cfg = SimpleNamespace(decode=SimpleNamespace(bs=[1], backend="full"))
    narrow_graph_ring = _plain_decode_cfg(
        dcp_size=8,
        dcp_comm_backend="a2a",
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        cuda_graph_max_bs_decode=1,
        max_running_requests=16,
        enable_linear_replayssm_spec=True,
        cuda_graph_config=full_narrow_cfg,
    )
    assert not any(
        "request-scoped ReplaySSM" in r
        for r in k3._config_disable_reasons(narrow_graph_ring, K3)
    )

    # Unlocked sizes align up to max(sizes), catching host-only ReplaySSM early.
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", "288")
    unlocked_align_ring = _plain_decode_cfg(
        dcp_size=8,
        dcp_comm_backend="a2a",
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        cuda_graph_max_bs_decode=48,
        max_running_requests=48,
        enable_linear_replayssm_spec=True,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(bs=[1, 2, 4, 8, 16, 32, 48], backend="full")
        ),
    )
    assert any(
        "request-scoped ReplaySSM" in r
        for r in k3._config_disable_reasons(unlocked_align_ring, K3)
    )
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)

    disabled_cfg = SimpleNamespace(decode=SimpleNamespace(bs=[1], backend="disabled"))
    eager_ring = _plain_decode_cfg(
        dcp_size=8,
        dcp_comm_backend="a2a",
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        cuda_graph_max_bs_decode=1,
        max_running_requests=16,
        enable_linear_replayssm_spec=True,
        cuda_graph_config=disabled_cfg,
    )
    assert any(
        "request-scoped ReplaySSM" in r
        for r in k3._config_disable_reasons(eager_ring, K3)
    )


def test_wide_will_run_and_model_disable_reasons_respect_caps(monkeypatch):
    """_wide_will_run() and SPEC.widths() honor max_running_requests and
    graph-vs-eager mode."""

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setattr(k3, "_host_only_mamba", lambda: True)
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)
    k3_spec, _, _ = _fresh_k3_specs()

    full_narrow_cfg = SimpleNamespace(decode=SimpleNamespace(bs=[1], backend="full"))
    disabled_cfg = SimpleNamespace(decode=SimpleNamespace(bs=[1], backend="disabled"))
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_spec",
        lambda: SimpleNamespace(
            speculative_algorithm="DSPARK", speculative_num_draft_tokens=6
        ),
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(max_running_requests=16),
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_max_bs_decode=16, cuda_graph_config=None)
        ),
    )
    assert k3._wide_will_run() is True

    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_max_bs_decode=1, cuda_graph_config=full_narrow_cfg
            )
        ),
    )
    assert k3._wide_will_run() is False

    # With graphs disabled, max_running_requests=1 stays narrow and =2 goes wide.
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(max_running_requests=1),
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_max_bs_decode=16, cuda_graph_config=disabled_cfg
            )
        ),
    )
    assert k3._wide_will_run() is False
    assert k3_spec.widths("gfx950") == tuple(range(1, 7))
    assert k3._wide_build_rows([6], 6) == []

    # Graph mode also respects max_running_requests=1 with locked bs=[1, 2].
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_max_bs_decode=2,
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(bs=[1, 2], backend="full")
                ),
            )
        ),
    )
    assert k3._wide_will_run() is False
    assert [w for w in k3_spec.widths("gfx950") if w % 6 == 0] == [6]

    # Eager plain decode with max_running_requests=1 caps narrow widths to (1,).
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_max_bs_decode=16, cuda_graph_config=disabled_cfg
            )
        ),
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_spec",
        lambda: SimpleNamespace(
            speculative_algorithm=None, speculative_num_draft_tokens=None
        ),
    )
    assert k3_spec.widths("gfx950") == (1,)

    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_spec",
        lambda: SimpleNamespace(
            speculative_algorithm="DSPARK", speculative_num_draft_tokens=6
        ),
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(max_running_requests=2),
    )
    assert k3._wide_will_run() is True
    routed_two = [w for w in k3_spec.widths("gfx950") if w % 6 == 0]
    assert routed_two == [6, 12]
    assert k3._wide_build_rows(routed_two, 6) == [12]


def test_model_disable_reasons_checks_hip_and_replayssm_only_when_wide(monkeypatch):
    """Missing MoE HIP paths, host-only ReplaySSM, and unified-memory ReplaySSM refuse
    when wide will run and stay allowed when narrow; both pre- and post-#51369 MoE
    layouts pass when their required HIP methods are present."""
    from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod
    from sgl_amd_mono.kimi_k31 import wide

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setattr(k3, "_host_only_mamba", lambda: True)
    monkeypatch.setattr(k3, "_unified_memory_enabled", lambda: True)
    monkeypatch.setattr(k1_mod, "_state_config", lambda: (False, []))
    monkeypatch.setattr(k1_mod, "_validate_in_proj_operands", lambda attn: None)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_exec",
        lambda: SimpleNamespace(
            mamba=SimpleNamespace(enable_linear_replayssm_spec=True)
        ),
    )
    layer = _fake_layer(kda=True)
    layer.self_attn.qkv_conv1d = object()
    monkeypatch.setattr(k3, "_wide_will_run", lambda: True)
    reasons_wide = _reasons(monkeypatch, layer)
    assert any("KimiK3MoE lacks gfx950 HIP paths" in r for r in reasons_wide), (
        reasons_wide
    )
    assert k3.HOST_ONLY_RING_REASON in reasons_wide
    assert k3.UNIFIED_RING_REASON in reasons_wide
    monkeypatch.setattr(k3, "_wide_will_run", lambda: False)
    assert _reasons(monkeypatch, layer) == []

    # Both pre-#51369 (attrs directly on moe) and post-#51369 (attrs on moe._hip) pass.
    monkeypatch.setattr(k3, "_host_only_mamba", lambda: False)
    monkeypatch.setattr(k3, "_unified_memory_enabled", lambda: False)
    monkeypatch.setattr(k3, "_wide_will_run", lambda: True)
    hip_attrs = {attr: object() for attr in wide._REQUIRED_MOE_HIP_ATTRS}
    pre_layer = _fake_layer(kda=True)
    pre_layer.self_attn.qkv_conv1d = object()
    for attr, val in hip_attrs.items():
        setattr(pre_layer.mlp, attr, val)
    assert _reasons(monkeypatch, pre_layer) == []
    post_layer = _fake_layer(kda=False)
    post_layer.mlp._hip = SimpleNamespace(**hip_attrs)
    assert _reasons(monkeypatch, post_layer) == []

    # Non-KDA (DSA) layers lacking HIP paths also refuse when wide runs.
    dsa_layer = _fake_layer(kda=False)
    reasons_dsa_wide = _reasons(monkeypatch, dsa_layer)
    assert any("KimiK3MoE lacks gfx950 HIP paths" in r for r in reasons_dsa_wide), (
        reasons_dsa_wide
    )
    monkeypatch.setattr(k3, "_wide_will_run", lambda: False)
    assert _reasons(monkeypatch, dsa_layer) == []


def test_unified_memory_replayssm_refused_in_wide_config(monkeypatch):
    """Wide Kimi-K3 refuses --enable-unified-memory with ReplaySSM (request-scoped rings),
    while narrow-only serving (unsupported L or WIDE=0) stays allowed."""
    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.setattr(k3, "_host_only_mamba", lambda: False)
    monkeypatch.setattr(k3, "_k3_aiter_opt", lambda: True)
    monkeypatch.setattr(k3, "_cfg_needs_attn_tp_gather", lambda cfg: False)
    wide_cfg = _plain_decode_cfg(
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=6,
        enable_linear_replayssm_spec=True,
        enable_unified_memory=True,
    )
    assert k3.UNIFIED_RING_REASON in k3._config_disable_reasons(wide_cfg, K3)
    narrow_cfg = _plain_decode_cfg(
        speculative_algorithm=None,
        speculative_num_draft_tokens=None,
        enable_linear_replayssm_spec=True,
        enable_unified_memory=True,
    )
    assert k3._config_disable_reasons(narrow_cfg, K3) == []


def test_mla_build_skips_layers_without_indexer_or_weight(monkeypatch):
    """Narrow mla_pre stays disabled on indexer-free layers (e.g. Kimi-K3) and
    indexed layers whose fused/q_b projections lack a plain .weight attribute."""
    import torch
    from sglang.srt import runtime_context

    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: SimpleNamespace(attn_dcp_size=1)
    )
    attn_no_idx = SimpleNamespace(
        fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=torch.zeros(1)),
        indexer=None,
    )
    attn_missing_idx = SimpleNamespace(
        fused_qkv_a_proj_with_mqa=SimpleNamespace(weight=torch.zeros(1)),
    )
    assert k3._mla_build(SimpleNamespace(self_attn=attn_no_idx), 8) is None
    assert k3._mla_build(SimpleNamespace(self_attn=attn_missing_idx), 8) is None

    # Indexed MLA layer with qweight-only fused_qkv_a_proj_with_mqa or missing q_b_proj
    # falls back cleanly instead of raising AttributeError.
    norm = SimpleNamespace(weight=torch.zeros(1), variance_epsilon=1e-6)
    res_proj = SimpleNamespace(weight=torch.zeros(7168, dtype=torch.bfloat16))
    attn_qweight = SimpleNamespace(
        fused_qkv_a_proj_with_mqa=SimpleNamespace(qweight=torch.zeros(1)),
        indexer=SimpleNamespace(),
        q_a_layernorm=norm,
        kv_a_layernorm=norm,
    )
    layer_qweight = SimpleNamespace(
        layer_idx=17,
        self_attn=attn_qweight,
        self_attention_res_norm=norm,
        self_attention_res_proj=res_proj,
        input_layernorm=norm,
    )
    assert k3._mla_build(layer_qweight, 8) is None


def test_runtime_graph_mul_base_falls_back_to_utils_common(monkeypatch):
    from sglang.srt.layers import dp_attention
    from sglang.srt.utils import common

    monkeypatch.delattr(
        dp_attention, "get_cuda_graph_batch_size_alignment", raising=False
    )
    monkeypatch.setattr(
        common, "get_cuda_graph_batch_size_alignment", lambda: 8, raising=False
    )
    assert k3._runtime_graph_mul_base() == 8


def test_w2_scale_steps_0_and_1_share_a_dword():
    # gfx950/stages/moe.w2_scales (OPT_DOWN_SC) loads one dword for the first
    # two K steps' codes and one, 64 dwords on, for the third
    from sgl_amd_mono.common.mx import scale_index

    for row in range(0, 3 * 3584, 7):
        for kb in range(4):
            i0, i1, i2 = (scale_index(row, st * 4 + kb, 16) for st in range(3))
            assert i0 // 4 == i1 // 4 and i1 % 4 == i0 % 4 + 2
            assert i2 // 4 == i0 // 4 + 64 and i2 % 4 == i0 % 4
