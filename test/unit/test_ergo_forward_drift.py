# SPDX-License-Identifier: Apache-2.0
"""SGLang forwards reproduced in the Ergo layer launch and runner.

Review the relevant SGLang change before updating any digest. In particular,
DSpark reads the post-layer residuals, not the normalized attention inputs.
"""

import hashlib
import inspect

import pytest
from sglang.srt.models import ergo

PINNED = {
    ("ErgoModel", "forward"): "8b87ace4224ba430",
    ("ErgoForCausalLM", "forward"): "18636e16471078de",
    ("ErgoBlock", "forward"): "66a22a0269466d68",
    ("ErgoAttention", "forward"): "f9d29437da67bd1b",
    ("ErgoMoEFeedForward", "forward"): "868f7c1e58f6eb6c",
    ("ErgoMoEFeedForward", "_routed_experts"): "4667fbcb44f0c65f",
}


@pytest.mark.parametrize(("cls", "method"), sorted(PINNED))
def test_served_forward(cls, method):
    code = inspect.getsource(getattr(getattr(ergo, cls), method))
    digest = hashlib.sha256(code.encode()).hexdigest()[:16]
    assert digest == PINNED[cls, method], (
        f"{cls}.{method} changed to {digest}. Review the ErgoRunner forward, "
        "the layer stages and the attention cache contract before repinning."
    )
