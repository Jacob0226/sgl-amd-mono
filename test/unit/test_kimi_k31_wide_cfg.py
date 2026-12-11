# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 wide launch tile configs keep every tile stage of a launch in one BLOCKS round.

A launch runs on BLOCKS CTAs; a tile stage with more tasks than BLOCKS sends CTAs
through a second round of its tiles. The task counts come from the launches' own
plans (``layer.plan`` for a KDA layer, ``dsa_post.plan`` for a DSA layer), so they
are what the kernels run, on CPU.
"""

import pytest

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.kimi_k3.gfx950.attention import kda as k1
from sgl_amd_mono.kimi_k31 import wide
from sgl_amd_mono.kimi_k31.gfx950 import dsa_post as dp
from sgl_amd_mono.kimi_k31.gfx950 import layer as lay
from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm

# the stages whose task count the tile configs set; the launches' other stages take one
# task a row, a (row, rank) or a (request, head), whatever the configs
TILE_STAGES = ("up", "inproj", "oproj", "rsred", "front", "sdown")

# DSpark verify tokens a request and the most requests a step holds at each deployed
# point (agentx/opt.sh after its run scripts and layouts: 8 tokens at c1/c4/c8, 6 at
# c16-c56; c1 runs Kimi-K3's narrow launch). The decode graphs cover every batch up to
# the most, so a point runs every request count, and every bucket, up to it.
RECIPE = {
    "c1": (8, 1),
    "c4": (8, 2),
    "c8": (8, 8),
    "c16": (6, 8),
    "c24": (6, 12),
    "c32": (6, 16),
    "c48": (6, 48),
    "c56": (6, 56),
}


def _cfg(cfgs) -> lay.LayerCfg:
    return lay.LayerCfg(*(Gemm(*(int(v) for v in c.split(":"))) for c in cfgs))


def _tile_tasks(b: int, L: int, cfgs) -> dict:
    """(launch, stage) -> tasks of every tile stage of bucket b's launches."""
    cfg = _cfg(cfgs)
    plans = {
        "kda": lay.plan(b, cfg, L, 3, 4, wide.NF, False)[0],
        "kda attn_res capture": lay.plan(b, cfg, L, 3, 4, wide.NF, "attn_res")[0],
        "kda prefix capture": lay.plan(b, cfg, L, 3, 4, wide.NF, "prefix")[0],
        "dsa_post": dp.plan(b, cfg.oproj, cfg.front, cfg.sdown, wide.NF, 3)[0],
    }
    tasks = {
        (kind, s.name): s.tasks
        for kind, pl in plans.items()
        for s in pl.stages
        if s.name in TILE_STAGES
    }
    # a renamed or dropped stage must not silently leave the check
    for kind in plans:
        want = TILE_STAGES if kind.startswith("kda") else TILE_STAGES[2:]
        stages = {n for k, n in tasks if k == kind}
        assert stages == set(want), (kind, sorted(tasks))
    return tasks


def _over(b: int, L: int, cfgs) -> dict:
    return {k: t for k, t in _tile_tasks(b, L, cfgs).items() if t > BLOCKS}


@pytest.mark.parametrize(
    "point", sorted(p for p, (L, reqs) in RECIPE.items() if L * reqs > wide.NARROW)
)
def test_every_recipe_bucket_fits_one_round(point: str) -> None:
    L, max_reqs = RECIPE[point]
    assert L in wide.SUPPORTED_L
    over = {}
    for r in wide.REQ_BUCKETS:
        if r <= max_reqs and L * r > wide.NARROW:
            b = L * r
            if bad := _over(b, L, wide.cfg_rows(b, L)):
                over[b] = bad
    assert not over, (point, over)


def _routed(L: int, max_reqs: int | None = None) -> set:
    """Request counts k31.SPEC routes to a launch at L draft tokens and request cap."""
    from types import SimpleNamespace

    import sgl_amd_mono
    from sgl_amd_mono.kimi_k31 import spec as k31

    cfg = SimpleNamespace(
        speculative_algorithm="DFLASH",
        speculative_num_draft_tokens=L,
        max_running_requests=max_reqs,
        cuda_graph_config=None,
        enable_two_batch_overlap=False,
        moe_a2a_backend="none",
        moe_dense_tp_size=None,
        disable_attn_tp_gather=False,
        tp_size=8,
    )
    token = sgl_amd_mono._RESOLVING_CFG.set(cfg)
    try:
        widths = k31.SPEC.widths("gfx950")
    finally:
        sgl_amd_mono._RESOLVING_CFG.reset(token)
    return {w // L for w in widths if w % L == 0}


def test_every_recipe_step_is_routed_to_a_launch(monkeypatch) -> None:
    """Every request count each point runs reaches a launch (one that does not runs SGLang's
    whole step, or pads to the next graph), and a step past NARROW rows is one the wide
    launch built for the point's L and cap serves, not another L's width left to SGLang."""
    from sgl_amd_mono.kimi_k3 import spec as k3

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.delenv(name="SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)
    missing = {
        point: sorted(set(range(1, max_reqs + 1)) - _routed(L, max_reqs))
        for point, (L, max_reqs) in RECIPE.items()
    }
    assert not any(missing.values()), missing
    off = {}
    for point, (L, max_reqs) in RECIPE.items():
        rows = [L * r for r in range(1, max_reqs + 1) if L * r > wide.NARROW]
        if not rows:
            continue
        runner = object.__new__(wide.Wide)
        runner._size(L, max_rows=rows[-1])  # what Wide.__init__ sizes for the point
        if bad := [b for b in rows if not runner.serves(b) or b > runner.buckets[-1]]:
            off[point] = bad
    assert not off, off


def test_every_draft_length_serves_every_request_count(monkeypatch) -> None:
    """Each L serves 2 .. REQ_BUCKETS[-1] requests: no width is dropped because another
    draft length reads it as more requests than a bucket holds."""
    from sgl_amd_mono.kimi_k3 import spec as k3

    monkeypatch.setattr(k3, "WIDE", True)
    monkeypatch.delenv(name="SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)
    want = {
        L: {r for r in range(2, wide.REQ_BUCKETS[-1] + 1) if L * r > wide.NARROW}
        for L in wide.SUPPORTED_L
    }
    missing = {L: sorted(want[L] - _routed(L)) for L in wide.SUPPORTED_L}
    assert not any(missing.values()), missing
    for L in wide.SUPPORTED_L:
        assert set(wide.widths_at(L)) == {L * r for r in want[L]}, L


def test_kimi_k31_c48_keeps_217s_in_proj_tiles() -> None:
    """No timing backs a different in_proj tile at 257-320 rows: Kimi-K3.1's c48 step (6 x 48
    = 288 rows) keeps #217's 192-row tiles, one round."""
    assert wide.cfg_rows(288, 6)[1] == "192:128:4:2:2"
    assert not _over(288, 6, wide.cfg_rows(288, 6))


@pytest.mark.parametrize("L", wide.SUPPORTED_L)
def test_every_bucket_fits_one_round(L: int) -> None:
    over = {}
    for r in wide.REQ_BUCKETS:
        b = L * r
        if b > wide.NARROW and (bad := _over(b, L, wide.cfg_rows(b, L))):
            over[b] = bad
    assert not over, (L, over)


def test_every_row_count_fits_one_round() -> None:
    """Not only today's buckets: a bucket or draft length added later within 9 ..
    max(SUPPORTED_L) x REQ_BUCKETS[-1] rows lands on a row count kept in one round."""
    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    over = {}
    for b in range(wide.NARROW + 1, top + 1):
        if bad := _over(b, 1, wide._row_cfgs(b)):
            over[b] = bad
    assert not over, over


def test_every_row_count_config_meets_tile_constraints() -> None:
    """The tile constraints the launch builds assert, checked on CPU at every row count."""
    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    for b in range(wide.NARROW + 1, top + 1):
        cfg = _cfg(wide._row_cfgs(b))
        up, inp, oproj, front, sdown = cfg.up, cfg.inp, cfg.oproj, cfg.front, cfg.sdown
        for g in (up, inp, oproj, front, sdown):
            # tile_mma: 8 waves, 16 x 16 MFMA tiles a wave
            assert g.wm * g.wn == 8, (b, g)
            assert g.bm % (16 * g.wm) == 0 and g.bn % (16 * g.wn) == 0, (b, g)
            assert BLOCKS % g.ks == 0, (b, g)
        # layer.kda_layer: split-K up / in_proj / front, one slice shared down
        assert up.ks > 1 and inp.ks > 1 and front.ks > 1 and sdown.ks == 1, (b, cfg)
        assert up.bm % up.ks == 0 and oproj.bm % oproj.ks == 0, (b, cfg)
        assert wide.SL % up.bn == 0 and wide.SL % oproj.bn == 0, (b, cfg)
        assert wide.H % sdown.bn == 0 and wide.H % oproj.bn == 0, (b, cfg)
        # K slices: whole 64-column steps (gemm_coll, chain), o_proj slices of whole heads
        # (kda_layer), and slices a rank's latent / hidden shard divides or is divided by
        ks_of = ((wide.LAT, up), (wide.H, inp), (wide.H, front), (lay.KO, oproj))
        for k, g in ks_of:
            assert k % g.ks == 0 and (k // g.ks) % 64 == 0, (b, k, g)
        assert (lay.KO // oproj.ks) % k1.HD == 0, (b, cfg)
        ktu, lsl = wide.LAT // up.ks, wide.LAT // wide.TP
        assert ktu % lsl == 0 or lsl % ktu == 0, (b, cfg)
        for kt in (wide.H // inp.ks, wide.H // front.ks):
            assert kt % wide.SL == 0 or wide.SL % kt == 0, (b, cfg)


def test_row_ranges_are_sorted_and_disjoint() -> None:
    for table in (
        wide.FRONT_ROW_RANGES,
        wide.INP_ROW_RANGES,
        wide.OPROJ_ROW_RANGES,
        wide.UP_ROW_RANGES,
        wide.SDOWN_ROW_RANGES,
    ):
        prev_hi = -1
        for lo, hi, _ in table:
            assert lo <= hi
            assert lo > prev_hi, f"overlapping or unsorted range {(lo, hi)}"
            prev_hi = hi


def test_row_fit_tiles_keep_the_sums_and_the_task_counts() -> None:
    """OPT_ROW_FIT only cuts row tiles: at every row count each stage keeps its K pieces, its weight tile and its
    task count (so its sums, counters and CTAs), covers the bucket, and meets the tile constraints."""
    from sgl_amd_mono.kimi_k31.opt import OPT_ROW_FIT

    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    changed = set()
    for b in range(wide.NARROW + 1, top + 1):
        base, fit = wide._row_cfgs(b), wide._row_cfgs(b, OPT_ROW_FIT)
        assert not _over(b, 1, fit), b
        for stage, (c0, c1) in enumerate(zip(base, fit)):
            if c0 == c1:
                continue
            changed.add(b)
            g0, g1 = (Gemm(*(int(v) for v in c.split(":"))) for c in (c0, c1))
            assert (g1.bn, g1.ks) == (g0.bn, g0.ks), (b, stage, c0, c1)
            tiles0, tiles1 = -(-b // g0.bm), -(-b // g1.bm)
            assert tiles1 == tiles0 and g1.bm < g0.bm, (b, stage, c0, c1)
            assert g1.wm * g1.wn == 8 and g1.bm % (16 * g1.wm) == 0, (b, stage, c1)
            assert g1.bn % (16 * g1.wn) == 0 and g1.bm % g1.ks == 0, (b, stage, c1)
    assert changed, "OPT_ROW_FIT changes no bucket"
    for table in (wide.FIT_OPROJ, wide.FIT_SDOWN):
        prev_hi = -1
        for lo, hi, _ in table:
            assert prev_hi < lo <= hi
            prev_hi = hi


def test_front_cols_tiles_keep_the_sums_and_fit_one_round() -> None:
    """OPT_FRONT_COLS only narrows the front's column tiles: the row tile and the K slices (so every element's
    sums) stay, every stage still fits one round, and the tile constraints hold."""
    from sgl_amd_mono.kimi_k31.opt import OPT_FRONT_COLS

    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    changed = set()
    for b in range(wide.NARROW + 1, top + 1):
        base, fit = wide._row_cfgs(b), wide._row_cfgs(b, OPT_FRONT_COLS)
        assert not _over(b, 1, fit), b
        assert base[:3] == fit[:3] and base[4] == fit[4], b
        if base[3] == fit[3]:
            continue
        changed.add(b)
        g0, g1 = (Gemm(*(int(v) for v in c.split(":"))) for c in (base[3], fit[3]))
        assert g1.ks == g0.ks and -(-b // g1.bm) == -(-b // g0.bm) == 1, (
            b,
            base[3],
            fit[3],
        )
        assert g1.bn < g0.bn and g1.wm * g1.wn == 8, (b, fit[3])
        assert g1.bm % (16 * g1.wm) == 0 and g1.bn % (16 * g1.wn) == 0, (b, fit[3])
        # tile_mma._shuffle: the f32 adds cover the tile in whole 64-element runs a wave
        assert g1.bm * g1.bn % (64 * 8) == 0 and g1.bm % g1.ks == 0, (b, fit[3])
    assert changed == set(range(97, 129)), sorted(changed)


def test_front_cols_small_tiles_keep_the_sums_and_fit_one_round() -> None:
    """OPT_FRONT_COLS_SMALL, as OPT_FRONT_COLS at 33 .. 64 rows: only the front's column tiles narrow."""
    from sgl_amd_mono.kimi_k31.opt import OPT_FRONT_COLS_SMALL

    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    changed = set()
    for b in range(wide.NARROW + 1, top + 1):
        base, fit = wide._row_cfgs(b), wide._row_cfgs(b, OPT_FRONT_COLS_SMALL)
        assert not _over(b, 1, fit), b
        assert base[:3] == fit[:3] and base[4] == fit[4], b
        if base[3] == fit[3]:
            continue
        changed.add(b)
        g0, g1 = (Gemm(*(int(v) for v in c.split(":"))) for c in (base[3], fit[3]))
        assert (g1.bm, g1.ks) == (g0.bm, g0.ks) and b <= g1.bm, (b, base[3], fit[3])
        assert g1.bn < g0.bn and g1.wm * g1.wn == 8, (b, fit[3])
        assert g1.bm % (16 * g1.wm) == 0 and g1.bn % (16 * g1.wn) == 0, (b, fit[3])
        assert g1.bm * g1.bn % (64 * 8) == 0 and g1.bm % g1.ks == 0, (b, fit[3])
    assert changed == set(range(33, 65)), sorted(changed)


def test_tail_groups_small_apply_up_to_the_ordered_sort_rows() -> None:
    """OPT_TAIL_GROUPS_SMALL is OPT_TAIL_GROUPS for the aux16 buckets of up to SORT_MAX_ROWS rows (each bucket
    reads its own bit), under every option word's tiles; the mask an expert doubles ``ecnt`` there."""
    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf
    from sgl_amd_mono.kimi_k31.opt import (
        OPT_FRONT_COLS_SMALL,
        OPT_SMALL_ROWS,
        OPT_TAIL_GROUPS,
        OPT_TAIL_GROUPS_SMALL,
    )

    assert mf.SORT_MAX_ROWS == OPT_SMALL_ROWS
    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    for tiles in (0, OPT_FRONT_COLS_SMALL):
        for b in range(wide.NARROW + 1, top + 1):
            cfg = _cfg(wide._row_cfgs(b, tiles))
            on = lay.tail_groups(
                b, cfg, wide.NF, "aux16", tiles | OPT_TAIL_GROUPS_SMALL
            )
            assert on == dp.tail_groups(
                b, cfg.front, cfg.sdown, wide.NF, "aux16", tiles | OPT_TAIL_GROUPS_SMALL
            )
            assert on == (b <= mf.SORT_MAX_ROWS), (b, tiles)
            assert mf.groups_bit(b) == (
                OPT_TAIL_GROUPS_SMALL if on else OPT_TAIL_GROUPS
            )
            assert not lay.tail_groups(
                b, cfg, wide.NF, "sgl", tiles | OPT_TAIL_GROUPS_SMALL
            )
            if not on:
                continue
            n_g = mf.route_groups(b)
            gf, gs = cfg.front, cfg.sdown
            n_f = -(-b // gf.bm) * -(-wide.NF // gf.bn) * gf.ks
            n_s = -(-b // gs.bm) * (lay.H // gs.bn)
            assert n_g + n_s <= BLOCKS and n_g <= BLOCKS - max(n_f, b), (
                b,
                n_g,
                n_f,
                n_s,
            )
    for b, words in ((60, 2), (72, 1)):
        cfg = _cfg(wide._row_cfgs(b))
        size = {
            r.name: r.nbytes
            for r in lay.plan(b, cfg, 6, 2, 2, wide.NF, tail_groups=True)[0].regions
        }
        assert size["ecnt"] == mf.E * 4 * words
        size = {
            r.name: r.nbytes
            for r in dp.plan(
                b, cfg.oproj, cfg.front, cfg.sdown, wide.NF, 2, tail_groups=True
            )[0].regions
        }
        assert size["ecnt"] == mf.E * 4 * words


def test_router_tiles_cover_the_front_and_keep_the_groups_clear() -> None:
    """OPT_ROUTER_TILES (tail mode 3) applies to the group builds whose front is one row tile: the router tiles
    then the tiles from the first latent column cover the front once, the flags' stride and the first shared
    tile follow ``mf.front_tiles``, the groups stay clear of the front's tasks, and the counters fit."""
    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf
    from sgl_amd_mono.kimi_k31.opt import (
        OPT_FRONT_COLS,
        OPT_FRONT_COLS_SMALL,
        OPT_ROUTER_TILES,
        OPT_TAIL_GROUPS,
        OPT_TAIL_GROUPS_SMALL,
    )

    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    grp = OPT_TAIL_GROUPS | OPT_TAIL_GROUPS_SMALL
    applied = set()
    for tiles in (0, OPT_FRONT_COLS | OPT_FRONT_COLS_SMALL):
        for b in range(wide.NARROW + 1, top + 1):
            cfg = _cfg(wide._row_cfgs(b, tiles))
            gf, gs = cfg.front, cfg.sdown
            assert (
                lay.tail_groups(b, cfg, wide.NF, "aux16", tiles | OPT_ROUTER_TILES) == 0
            )
            mode = lay.tail_groups(
                b, cfg, wide.NF, "aux16", tiles | grp | OPT_ROUTER_TILES
            )
            assert mode == dp.tail_groups(
                b, gf, gs, wide.NF, "aux16", tiles | grp | OPT_ROUTER_TILES
            )
            assert mode == (
                0
                if b > mf.GROUP_MAX_ROWS
                else 3
                if b <= gf.bm and gf.bm in mf.ROUTER_TILE
                else 1
            ), (b, tiles, mode)
            assert lay.tail_groups(b, cfg, wide.NF, "aux16", tiles | grp) == (mode > 0)
            if mode != 3:
                continue
            applied.add(b)
            rbn, wm, wn = mf.ROUTER_TILE[gf.bm]
            assert wm * wn == 8 and gf.bm % (16 * wm) == 0 and rbn % (16 * wn) == 0
            assert gf.bm * rbn % (64 * 8) == 0
            ft, uni = mf.front_tiles(gf.bn, rbn), mf.front_tiles(gf.bn)
            assert ft["ntr"] * rbn >= mf.L0 > (ft["ntr"] - 1) * rbn
            n_main = ft["tnf"] - ft["ntr"]
            assert mf.L0 + n_main * gf.bn >= mf.NF > mf.L0 + (n_main - 1) * gf.bn
            # gathered tiles: the router tiles and the others that start below the shared columns
            main0 = [mf.L0 + j * gf.bn for j in range(n_main)]
            assert ft["ntg"] == ft["ntr"] + sum(n0 < mf.S0 for n0 in main0)
            assert ft["t0"] == ft["ntr"] + min(
                j for j, n0 in enumerate(main0) if n0 + gf.bn > mf.S0
            )
            assert 8 * ft["ntr"] <= 64 and 8 * -(-ft["ntg"] // 2) <= 64
            n_f, n_s = ft["tnf"] * gf.ks, -(-b // gs.bm) * (lay.H // gs.bn)
            n_g = mf.route_groups(b)
            assert n_f <= BLOCKS and n_g <= BLOCKS - max(n_f, b) and n_g + n_s <= BLOCKS
            assert ft["tnf"] - uni["tnf"] <= min(lay.ROUTER_CNT, dp.ROUTER_CNT)
            sizes = {
                r.name: r.nbytes
                for r in lay.plan(b, cfg, 6, 2, 2, wide.NF, tail_groups=mode)[0].regions
            }
            nbf = -(-b // (gf.bm // gf.ks))
            assert sizes["fgf"] == 8 * nbf * ft["ntg"] * 8
            assert sizes["smark"] == nbf * ft["tnf"] * 8
    assert applied == set(range(33, mf.GROUP_MAX_ROWS + 1)), sorted(applied)[:4]


def test_pad_units_are_the_whole_16_row_units_past_a_one_tile_bucket() -> None:
    """``tile_mma.pad_units`` (OPT_PAD_SKIP): the stage's one row tile holds a 16-row MFMA unit with no row, or
    (a tile of more than 64 rows) any row past the bucket."""
    from sgl_amd_mono.kimi_k31.gfx950.stages.tile_mma import pad_units

    assert [m for m in range(1, 65) if pad_units(m, 64)] == list(range(1, 49))
    assert [m for m in range(65, 97) if pad_units(m, 96)] == list(range(65, 96))
    assert pad_units(108, 128) and pad_units(120, 128) and not pad_units(128, 128)
    assert not pad_units(66, 64) and not pad_units(288, 192)


def test_tail_groups_fit_beside_the_front_and_the_shared_down() -> None:
    """OPT_TAIL_GROUPS applies at 65 .. GROUP_MAX_ROWS rows of an aux16 sort build, under every option word's tiles:
    there the group CTAs hold no front task and no situ row, the shared down tasks fit after them in one round, a
    top-k wave and a copy wave a row fit a CTA, and the plans carry the groups' scratch regions only then."""
    from sgl_amd_mono.common.plan import WAVES
    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf
    from sgl_amd_mono.kimi_k31.opt import OPT_FRONT_COLS, OPT_ROW_FIT, OPT_TAIL_GROUPS

    assert 2 * mf.GROUP_ROWS == WAVES
    assert mf.HEAD_SLOTS == mf.E // 64 + 1
    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    applied = set()
    for tiles in (0, OPT_ROW_FIT, OPT_FRONT_COLS, OPT_ROW_FIT | OPT_FRONT_COLS):
        for b in range(wide.NARROW + 1, top + 1):
            cfg = _cfg(wide._row_cfgs(b, tiles))
            opt = tiles | OPT_TAIL_GROUPS
            on = lay.tail_groups(b, cfg, wide.NF, "aux16", opt)
            assert on == dp.tail_groups(b, cfg.front, cfg.sdown, wide.NF, "aux16", opt)
            assert on == (mf.SORT_MAX_ROWS < b <= mf.GROUP_MAX_ROWS), (b, tiles)
            assert not lay.tail_groups(b, cfg, wide.NF, "aux16", tiles)
            assert not lay.tail_groups(b, cfg, wide.NF, "sgl", opt)
            assert not lay.tail_groups(b, cfg, wide.NF, None, opt)
            if not on:
                continue
            applied.add(b)
            n_g = mf.route_groups(b)
            gf, gs = cfg.front, cfg.sdown
            n_f = -(-b // gf.bm) * -(-wide.NF // gf.bn) * gf.ks
            n_s = -(-b // gs.bm) * (lay.H // gs.bn)
            assert n_g * mf.GROUP_ROWS >= b and n_g + n_s <= BLOCKS, (b, n_g, n_s)
            assert n_g <= BLOCKS - n_f and n_g <= BLOCKS - b, (b, n_g, n_f)
    assert applied == set(range(mf.SORT_MAX_ROWS + 1, mf.GROUP_MAX_ROWS + 1))
    cfg = _cfg(wide._row_cfgs(72))
    for on in (False, True):
        names = {
            r.name
            for r in lay.plan(72, cfg, 6, 2, 2, wide.NF, tail_groups=on)[0].regions
        }
        assert ({"ecnt", "emark", "rmark"} <= names) == on
        names = {
            r.name
            for r in dp.plan(
                72, cfg.oproj, cfg.front, cfg.sdown, wide.NF, 2, tail_groups=on
            )[0].regions
        }
        assert ({"ecnt", "emark", "rmark"} <= names) == on


def test_default_option_word_tiles_fit_one_round() -> None:
    """The tiles of the word a server runs (``opt.WIDE_OPT``: every tile-config bit together) keep every tile
    stage of every row count in one round."""
    from sgl_amd_mono.kimi_k31.opt import WIDE_OPT

    top = max(wide.SUPPORTED_L) * wide.REQ_BUCKETS[-1]
    over = {}
    for b in range(wide.NARROW + 1, top + 1):
        if bad := _over(b, 1, wide._row_cfgs(b, WIDE_OPT)):
            over[b] = bad
    assert not over, over
