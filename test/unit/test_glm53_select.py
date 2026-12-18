"""The GLM-5.3 gfx950 sliced top-k plan on CPU (RFC #43949): a row's top-k runs on up
to INDEX_SEL_SLICES slices, runs of its keys in position order, and the kernel calls
the same ``select_slices`` on traced values. On Python ints: a launch's slices hold
the most keys its X region and their 16-bit counts allow, up to the keys that let
every row select in one round of the grid; the slices tile a row's keys once, none
empty, each within its slice's keys; the slice tasks of every width are whole rows of
the grid, and the stages run in the order the selection's hand-offs need."""

import pytest

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.glm53.gfx950 import layout as L
from sgl_amd_mono.glm53.gfx950.tiles import THREADS
from sgl_amd_mono.glm53.spec import WIDTHS

MAX_SEQ = 1 << 20
KEYS = L.INDEX_SEL_SLICE_KEYS
CHUNK = THREADS * L.INDEX_SEL_ITEMS
BLOCK = 64
TOPK = 2048
# an X region that holds any selection, one that holds 16K keys a slice, and one
# that holds less than a row's keys over every slice (it grows to them)
ROOMS = [1 << 30, L.paged_select_lds(4 * CHUNK, BLOCK)[3] + TOPK, CHUNK]
BOUNDS = [1, 2, 2047, 2048, 2049, KEYS, KEYS + 1, 2 * KEYS, 2 * KEYS + 1, 65535, 65536,
          65537, 100003, 131072, 262144, 262144 + 48, MAX_SEQ - 1, MAX_SEQ]  # fmt: skip


def _keys(max_seq, rows, room):
    return L.slice_keys(max_seq, rows, BLOCK, THREADS, room, TOPK)


@pytest.mark.parametrize("room", ROOMS)
@pytest.mark.parametrize("rows", WIDTHS)
@pytest.mark.parametrize("max_seq", [4096, 202752, 300032, MAX_SEQ])
def test_a_launch_s_slices_hold_the_keys_its_x_region_allows(max_seq, rows, room):
    keys = _keys(max_seq, rows, room)
    least = -(-max_seq // L.INDEX_SEL_SLICES // CHUNK) * CHUNK
    need = -(-max_seq // L.round_slices(rows) // CHUNK) * CHUNK

    def fits(k):
        return k < 1 << 16 and L.paged_select_lds(k, BLOCK)[3] + TOPK <= room

    # whole chunks with 16-bit counts, and every row's keys over INDEX_SEL_SLICES
    assert keys % CHUNK == 0 and keys < 1 << 16 and keys >= least
    # the keys of one round of the grid where they fit, else the most that fit (or a
    # row's keys over every slice, for which the X region grows)
    assert keys <= max(need, least)
    assert keys == least or fits(keys)
    assert keys == max(need, least) or not fits(keys + CHUNK)


@pytest.mark.parametrize("room", ROOMS)
@pytest.mark.parametrize("rows", WIDTHS)
@pytest.mark.parametrize("bound", BOUNDS + list(range(3, MAX_SEQ, 7919)))
def test_slices_tile_a_rows_keys_once_in_position_order(bound, rows, room):
    keys = _keys(MAX_SEQ, rows, room)
    n, per = L.select_slices(bound, rows, keys)
    assert 1 <= n <= L.INDEX_SEL_SLICES
    # slice c takes keys [c * per, min((c + 1) * per, bound)): each nonempty, all taken
    assert (n - 1) * per < bound <= n * per
    # a slice per INDEX_SEL_SLICE_KEYS keys up to one round of the grid, then the
    # fewest slices that hold their keys
    most = L.round_slices(rows)
    assert n == max(min(-(-bound // KEYS), most), -(-bound // keys))
    assert n * rows <= BLOCKS or n == -(-bound // keys)
    # a slice's keys fit its LDS and its counts 16 bits
    assert per <= keys < 1 << 16


@pytest.mark.parametrize("rows", WIDTHS)
def test_every_row_selects_in_one_round_where_its_slices_fit(rows):
    # GLM-5.3's 202752-token context, with room for the keys
    keys = _keys(202752, rows, ROOMS[0])
    for bound in (1, KEYS, 65536, 131072, 202752):
        n, _ = L.select_slices(bound, rows, keys)
        assert n * rows <= BLOCKS


def test_an_empty_row_has_one_slice():
    assert all(
        L.select_slices(0, rows, _keys(MAX_SEQ, rows, ROOMS[0])) == (1, 0)
        for rows in WIDTHS
    )


@pytest.mark.parametrize("rows", WIDTHS)
def test_slice_tasks_are_whole_rows_of_the_grid_between_score_and_split(rows):
    stages = L.stage_tasks(rows, 8, 2048, with_indexer=True, index_max_seq=MAX_SEQ)
    tasks = dict(stages)
    assert tasks["index_slice"] == rows * L.INDEX_SEL_SLICES
    assert BLOCKS % L.INDEX_SEL_SLICES == 0
    assert tasks["index_score"] == BLOCKS
    assert tasks["index_key"] == rows
    order = [name for name, _ in stages]
    chain = ["q_norm", "index_key", "index_q", "index_qh", "index_score",
             "index_slice", "split"]  # fmt: skip
    assert [order.index(name) for name in chain] == sorted(
        order.index(name) for name in chain
    )
