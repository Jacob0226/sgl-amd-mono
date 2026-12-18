"""The Kimi-K3 forward this plugin reproduces, pinned by source digest.

``_Built`` replaces the whole model forward for a routed step. So
``_backbone``, ``_layer`` and ``_pre_o_proj`` are a copy of what SGLang's own
forward does. ``SGLANG_READS`` catches a rename. It cannot catch a changed
branch. A changed branch here gives wrong tokens on routed steps and right
tokens everywhere else, which is the hardest kind of bug to find.

This test fails whenever one of those functions changes at all, including on a
comment. That is deliberate, and it is noisy.

When it fails, do this. Read the SGLang function next to the plugin function
named below. Decide whether the change affects a routed step. Update
``_Built`` if it does. Then put the new digest here, in the same commit. Never
update a digest without reading the diff. That is the whole point of the test.
"""

import hashlib
import inspect

import pytest
from sglang.srt.models import kimi_k3

# (class, method) -> sha256 prefix of inspect.getsource, and what in
# sgl_amd_mono/kimi_k3/spec.py reproduces it
PINNED = {
    ("KimiK3ForConditionalGeneration", "forward"): (
        "e35d07d1e2292cff",
        "_Built.forward",
    ),
    # SGLang a841149815: the multimodal sequence-parallel gather also needs
    # pp world size 1 and embeds; routed steps never take that branch
    ("KimiK3LinearForCausalLM", "forward"): (
        "888cd7741f789536",
        "_Built.language_forward",
    ),
    ("KimiK3LinearModel", "forward"): (
        "de1b4a8b58f8678a",
        "_Built._backbone",
    ),
    # SGLang #54827 and #57134 changed only the DWDP hooks (on_attn_end, then the
    # _kda_dwdp -> _dense_dwdp rename); _Built._layer does not reproduce them
    # SGLang #54663: only the DWDP hooks again (shared-expert DWDP on pure-TP prefill)
    ("KimiK3DecoderLayer", "forward"): (
        "e35e8f7cc99c5b6a",
        "_Built._layer",
    ),
    # SGLang #56850 changed only the sequence-parallel gather, which decode and
    # verify never run
    # SGLang #54663: an after_gather DWDP hook, None unless DWDP is on
    ("KimiK3DecoderLayer", "_run_self_attn"): (
        "b1a68fb6aa0e511f",
        "_Built._pre_o_proj",
    ),
    # what _run_self_attn runs outside a sequence-parallel prefill
    ("KimiK3DecoderLayer", "_attend"): (
        # SGLang #53323 ends it with an NPU-only KV prefetch (a no-op on ROCm)
        "51156f11b0b3b988",
        "_Built._pre_o_proj",
    ),
}


def _digest(cls: str, method: str) -> str:
    src = inspect.getsource(getattr(getattr(kimi_k3, cls), method))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


@pytest.mark.parametrize(
    ("cls", "method"), sorted(PINNED), ids=lambda p: p if isinstance(p, str) else str(p)
)
def test_the_reproduced_forward_has_not_drifted(cls, method):
    want, mirror = PINNED[cls, method]
    got = _digest(cls, method)
    assert got == want, (
        f"{cls}.{method} changed ({want} -> {got}). "
        f"sgl_amd_mono/kimi_k3/spec.py's {mirror} reproduces it: read the diff, "
        f"update {mirror} if a routed decode or verify step is affected, then put "
        f"{got} here in the same commit."
    )
