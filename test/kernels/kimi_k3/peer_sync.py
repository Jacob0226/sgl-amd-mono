# SPDX-License-Identifier: Apache-2.0
"""A one-CTA peer barrier for the timing scripts (``time_k2.py --sync 2``).

An all-reduce in the timed graph lines the ranks up, but its own exit skew
(tens of us across ranks, varying run to run) lands in every rank's event
time. Here each rank puts the step's tag in its slot of every rank's buffer
(system scope) and polls its own buffer for every rank's: ranks leave within
a cross-GPU hop of each other. The tag is the K2 step tag at a slot no
launch of the timing script uses, so nothing is zeroed between replays.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common.ops import load_ptr64, peer_bases
from sgl_amd_mono.common.plan import THREADS
from sgl_amd_mono.common.sync import Mailbox, preg
from sgl_amd_mono.kimi_k3.gfx950.tag import TAG_SLOTS, step_tag

TP = 8
BYTES = TP * 8  # a pair a rank
_STREAM = fx.Stream(None)
_BUILT = {}


def _build():
    if "k" in _BUILT:
        return _BUILT["k"]

    @flyc.kernel(name="k3_time_peer_sync", known_block_size=[THREADS, 1, 1])
    def peer_sync(peers: Int64, rank: Int32, epoch: Int64):
        tid = fx.thread_idx.x
        mb = Mailbox(step_tag(epoch, TAG_SLOTS - 1))
        # bound before the traced branches (an object inside one is carried state)
        put, poll = mb.put, mb.poll
        bases = peer_bases(peers, TP)
        base = bases[0]
        for p in range_constexpr(1, TP):
            base = (tid == p).select(bases[p], base)
        to = preg(base, 0, "sync")
        mine = preg(load_ptr64(peers, rank), 0, "sync")
        if tid < TP:
            put(to, rank, fx.Int32(1))
        gpu.barrier()
        if tid < TP:
            poll([(mine, tid, 1)])
        gpu.barrier()

    @flyc.jit
    def launch(peers: Int64, rank: Int32, epoch: Int64, stream: fx.Stream = _STREAM):
        peer_sync(peers, rank, epoch).launch(grid=(1,), block=(THREADS,), stream=stream)

    _BUILT["k"] = launch
    return launch


def peer_sync(peers, rank, epoch, stream):
    """``peers``: a PeerBuffer's device address table (BYTES or more a rank)."""
    _run_compiled(_build(), peers.data_ptr(), rank, epoch.data_ptr(), stream)
