# SPDX-License-Identifier: Apache-2.0
"""CPU layout and admission checks for Ergo fused global FP8 attention."""

import pytest

from sgl_amd_mono.ergo.gfx950.base import BLOCKS
from sgl_amd_mono.ergo.gfx950.stages import global_attn as GA


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("s", [7, 9, 14])
def test_stage_a_ctas_never_exceeds_blocks(tp: int, s: int):
    assert GA.prefix_splits(s, tp) >= 1
    assert GA.stage_a_ctas(s, tp) <= BLOCKS


def test_supported_widths_gate():
    assert GA.supports(7) is True
    assert GA.supports(14) is True
    assert GA.supports(9) is False
