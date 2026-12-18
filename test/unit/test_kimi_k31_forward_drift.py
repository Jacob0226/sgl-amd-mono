"""The Kimi-K3.1 forward that kimi_k31 reproduces for a routed step, pinned by
source digest on SGLang main (fbb46d0fab, which merged the Kimi-K3.1 branch).

``wide.Wide.backbone`` reproduces the backbone, and ``Wide._tail_front`` a DSA
layer's forward up to its MoE's TP partials; the outer forwards are Kimi-K3's
``_Built``, pinned in test_kimi_k3_forward_drift.py. The layer forward's MegaMoE and CP-shard MLP branches and the causal-LM
forward's CP branch are not taken by a routed verify step (no MoE a2a backend, CP
only on context-parallel extends), nor are its dense DWDP hooks or the sequence-parallel
branches (PD prefill and extends only).
"""

import hashlib
import inspect

import pytest
from sglang.srt.models import kimi_k3

PINNED = {
    ("KimiK3LinearModel", "forward"): ("de1b4a8b58f8678a", "wide.Wide.backbone"),
    # SGLang #54827 and #57134: only the DWDP hooks changed (on_attn_end, then the
    # _kda_dwdp -> _dense_dwdp rename), which a routed verify step does not run
    # SGLang #54663: only the DWDP hooks again (shared-expert DWDP on pure-TP prefill)
    ("KimiK3DecoderLayer", "forward"): (
        "e35e8f7cc99c5b6a",
        "wide.Wide._tail_front / _dsa_step",
    ),
}


def _digest(cls: str, method: str) -> str:
    src = inspect.getsource(getattr(getattr(kimi_k3, cls), method))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


@pytest.mark.parametrize(
    ("cls", "method"), sorted(PINNED), ids=lambda p: p if isinstance(p, str) else str(p)
)
def test_the_served_forward_has_not_drifted(cls, method):
    want, mirror = PINNED[cls, method]
    got = _digest(cls, method)
    assert got == want, (
        f"{cls}.{method} changed ({want} -> {got}). sgl_amd_mono/kimi_k31's "
        f"{mirror} reproduces it: read the diff, update {mirror} if a routed "
        f"verify step is affected, then put {got} here."
    )
