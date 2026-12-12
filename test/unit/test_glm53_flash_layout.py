"""The GLM-5.3-Flash grouped MoE's task split on CPU: at every unit count of every
width and TP, each CTA's up/gate and down ranges add up to an equal share of both
stages, and each stage's ranges partition its tasks (no task runs twice)."""

import pytest

from sgl_amd_mono.glm53_flash import HF_CONFIG
from sgl_amd_mono.glm53_flash.gfx950.config import HIDDEN
from sgl_amd_mono.glm53_flash.gfx950.layout import grouped_split, grouped_units_max
from sgl_amd_mono.glm53_flash.gfx950.tiles import BLOCKS, WAVES


def _tasks_a_unit(tp):
    """(up/gate, down) tasks of one unit, as the kernel counts them."""
    inter = HF_CONFIG["moe_intermediate_size"] // tp
    rgw = max(1, 16 // (inter // 128))
    return inter // 32, HIDDEN // (rgw * WAVES * 16)


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("rows", [2, 4, 8, 16])
def test_the_grouped_split_partitions_each_stage_and_shares_both_equally(tp, rows):
    ug_c, dn_c = _tasks_a_unit(tp)
    for units in range(1, grouped_units_max(rows) + 1):
        n_ug, n_dn = units * ug_c, units * dn_c
        share = (n_ug + n_dn) / BLOCKS
        ug_end = dn_end = 0
        for b in range(BLOCKS):
            ug_lo, ug_hi, dn_lo, dn_hi = grouped_split(b, n_ug, n_dn, BLOCKS)
            assert (ug_lo, dn_lo) == (ug_end, dn_end), (units, b)
            assert ug_hi >= ug_lo and dn_hi >= dn_lo, (units, b)
            total = ug_hi - ug_lo + dn_hi - dn_lo
            assert int(share) <= total <= int(share) + 1, (units, b)
            ug_end, dn_end = ug_hi, dn_hi
        assert (ug_end, dn_end) == (n_ug, n_dn), units
