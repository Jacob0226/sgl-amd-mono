# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 wide launches: the option word a server runs."""

from sgl_amd_mono.kimi_k31 import opt, wide


def test_default_option_word_is_every_bit(monkeypatch) -> None:
    """A server runs every option bit unless ``SGLANG_AMD_MONO_K31_WIDE_OPT`` gives another word (0: none)."""
    bits = [
        v
        for k, v in vars(opt).items()
        if k.startswith("OPT_") and k != "OPT_SMALL_ROWS"
    ]
    assert all(v > 0 and v & (v - 1) == 0 for v in bits) and len(set(bits)) == len(bits)
    assert sum(bits) == opt.WIDE_OPT
    monkeypatch.delenv(name="SGLANG_AMD_MONO_K31_WIDE_OPT", raising=False)
    assert wide._layer_opt() == opt.WIDE_OPT
    monkeypatch.setenv(name="SGLANG_AMD_MONO_K31_WIDE_OPT", value="0")
    assert wide._layer_opt() == 0


def test_default_option_word_tiles_meet_the_tile_constraints() -> None:
    """The default word's tile configs differ from option word 0's only in stages the tile-config bits name, and
    cover the bucket at every row count."""
    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    for b in range(wide.NARROW + 1, top + 1):
        for c0, c1 in zip(wide._row_cfgs(b), wide._row_cfgs(b, opt.WIDE_OPT)):
            bm0, bn0, _, _, ks0 = (int(v) for v in c0.split(":"))
            bm1, bn1, wm, wn, ks1 = (int(v) for v in c1.split(":"))
            assert ks1 == ks0 and wm * wn == 8, (b, c0, c1)
            assert -(-b // bm1) == -(-b // bm0), (b, c0, c1)
            assert bm1 % (16 * wm) == 0 and bn1 % (16 * wn) == 0, (b, c1)
