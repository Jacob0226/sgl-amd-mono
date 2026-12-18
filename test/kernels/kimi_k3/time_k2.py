# SPDX-License-Identifier: Apache-2.0
"""Kernel-only time of the Kimi-K3 layer launch (K2) at TP8, synthetic weights.

    torchrun --nproc-per-node 8 test/kernels/kimi_k3/time_k2.py --rows 6 --flush 1024

Each iteration bumps the step epoch, optionally writes a ``--flush`` MB buffer
first (1024 evicts L2 and MALL: serving reads a layer's weights cold), and times
one eager launch with events. Prints every rank's median and the max over ranks
(the step waits for the slowest rank).
"""

import argparse
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(__file__))
import check_common  # noqa: E402


def sync_graph(rank, cpu, dev, epoch):
    """--sync 2: a graph of a one-CTA peer barrier, replayed before the first
    event, so a launch is timed from the moment its rank left the barrier."""
    import peer_sync

    from sgl_amd_mono.common.peer import PeerBuffer

    sp = PeerBuffer(4096, cpu, rank, check_common.TP, dev)
    sp.bytes.zero_()
    torch.cuda.synchronize()
    dist.barrier(group=cpu)

    def sync():
        peer_sync.peer_sync(sp.addresses, rank, epoch, torch.cuda.current_stream())

    sync()  # compile, outside any capture
    torch.cuda.synchronize()
    gs = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gs):
        sync()
    gs.keep = sp  # the graph holds the buffer's addresses
    return gs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument(
        "--flush",
        type=int,
        default=1024,
        help="MB written before each launch, 0 = warm",
    )
    ap.add_argument(
        "--fold", type=int, default=1, help="K2Build.fold (1: the serving form)"
    )
    ap.add_argument(
        "--sync",
        type=int,
        default=0,
        help="1: an all-reduce right before K2 in its graph, so ranks start together; "
        "2: a peer barrier (peer_sync.py) in a graph of its own, replayed before the "
        "first event: no host replay skew or all-reduce in the times (also --arms)",
    )
    ap.add_argument(
        "--opt",
        type=int,
        default=-1,
        help="K2Build.opt (the OPT_* bits; -1: K2_OPT, as served)",
    )
    ap.add_argument(
        "--experts",
        type=int,
        default=0,
        help="N >= 16: the router's bias lifts N experts, so every row picks its "
        "16 among them and the rows share experts (0: free routing, ~120 distinct "
        "at 8 rows); the distinct count the launch routed is printed",
    )
    ap.add_argument(
        "--arms",
        default="",
        help="an A/B in one process: comma-separated opt[@experts[@probe[@xp]]] arms, each "
        "its own graph, timed --rounds times in the order A B .. B A (so drift "
        "cancels); prints every arm's mean over ranks of the per-rank medians, a "
        "round a column. With --timeline, an arm's dumps go to DIR/arm<i>",
    )
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument(
        "--probe",
        type=int,
        default=0,
        help="1 with --timeline: the hand-off probe's points (K2Build.probe)",
    )
    ap.add_argument(
        "--timeline",
        default="",
        help="dir: a timeline build, its last dumps saved as r<rank>_<i>.pt",
    )
    args = ap.parse_args()
    check_common.ROWS = args.rows
    import check_k2  # noqa: E402 -- reads ROWS at import

    rank, dev, cpu = check_common.setup()
    from sgl_amd_mono.common import guard
    from sgl_amd_mono.common.peer import PeerBuffer
    from sgl_amd_mono.kimi_k3.gfx950 import layer as k2

    peers = PeerBuffer(k2.peer_alloc_bytes(), cpu, rank, check_common.TP, dev)
    k2.init_peer(peers.bytes)
    epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=dev)
    ticks = guard.deadline_ticks(30.0)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
    scratch = torch.zeros(k2.scratch_alloc_bytes(), dtype=torch.uint8, device=dev)
    w = check_common.moe_weights(rank, dev, guint=False)
    w.update(check_k2.layer_weights(rank, dev))

    def lifted(n):
        if not n:
            return w
        assert 16 <= n <= w["bias"].numel()
        lift = torch.arange(n, device=dev) * w["bias"].numel()
        bias = w["bias"].clone()
        bias[lift // n] += 10.0
        return dict(w, bias=bias)

    w0 = w
    w = lifted(args.experts)
    junk = torch.empty(max(args.flush, 1) << 20, dtype=torch.uint8, device=dev)

    from sgl_amd_mono.common.plan import BLOCKS

    tl = (
        torch.zeros(BLOCKS, k2.TL_POINTS, dtype=torch.int64, device=dev)
        if args.timeline
        else None
    )

    if args.arms:
        return ab(
            args, k2, check_k2, lifted, w0, scratch, peers, epoch, rank, dev, cpu, junk
        )

    keys = []

    def launch():
        _, _, key = check_k2.run(
            k2,
            w,
            scratch,
            reset=False,
            peers=peers,
            epoch=epoch,
            rank=rank,
            layer=1,
            guint=False,
            fold=bool(args.fold),
            tl=tl,
            opt=k2.K2_OPT if args.opt < 0 else args.opt,
            probe=bool(args.probe),
        )
        keys.append(key)

    # Graph replays, as serving runs it: an eager @flyc.jit launch rebuilds its
    # cache key on the host (~150 us at K2's argument count), which events
    # around an eager call would time. One graph bumps the epoch (and flushes),
    # the other is the launch alone.
    epoch[0].add_(1)
    launch()  # compile, outside any capture
    torch.cuda.synchronize()
    pre, g = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(pre):
        if args.flush:
            junk.add_(1)
        epoch[0].add_(1)
    one = torch.ones(1, device=dev)
    if args.sync:
        dist.all_reduce(one)  # the communicator, outside the capture
        torch.cuda.synchronize()
    gs = sync_graph(rank, cpu, dev, epoch) if args.sync == 2 else None
    with torch.cuda.graph(g):
        if args.sync == 1:
            # ranks leave this together: K2's waits then measure its own chain,
            # not the replays' start skew (events then include the all-reduce)
            dist.all_reduce(one)
        launch()
    times = []
    for it in range(args.iters + 5):
        pre.replay()
        torch.cuda.synchronize()
        dist.barrier(group=cpu)
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        if gs is not None:
            gs.replay()
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        if it >= 5:
            times.append(a.elapsed_time(b) * 1e3)
        if tl is not None and it >= args.iters:
            os.makedirs(args.timeline, exist_ok=True)
            torch.save(tl.cpu(), f"{args.timeline}/r{rank}_{it}.pt")
            tl.zero_()
    nu = k2.route_experts(scratch, keys[0]).unique().numel()
    med = statistics.median(times)
    out = [None] * check_common.TP
    dist.all_gather_object(out, med, group=cpu)
    if rank == 0:
        print(
            f"K2 rows={args.rows} fold={args.fold} opt={args.opt} flush={args.flush}MB "
            f"experts={nu}: per-rank median us "
            + " ".join(f"{t:.1f}" for t in out)
            + f" | max {max(out):.1f} mean {statistics.mean(out):.1f}",
            flush=True,
        )
    dist.destroy_process_group()


# --arms with --timeline: the points whose last CTA is printed (us, mean over ranks)
TL_MARKS = (1, 9, 11, 3, 16, 5, 7)
TL_NAMES = ("o_proj / reduce", "mix", "route table", "gate/up", "down", "lnorm", "end")


def ab(args, k2, check_k2, lifted, w0, scratch, peers, epoch, rank, dev, cpu, junk):
    """--arms: every arm's graph, then the rounds; see the option."""
    from sgl_amd_mono.common import guard
    from sgl_amd_mono.common.plan import BLOCKS

    # the ranks compile an arm one after another (the kernel cache's lock), so
    # the first rank's compile launch waits for the last one's that long
    ticks = guard.deadline_ticks(600.0)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
    arms = []
    t_start = time.time()
    one = torch.ones(1, device=dev)
    dist.all_reduce(one)  # the communicator, outside the captures
    torch.cuda.synchronize()
    for i, spec in enumerate(args.arms.split(",")):
        f = [int(x) for x in spec.split("@")] + [0, 0, 0]
        opt = k2.K2_OPT if f[0] < 0 else f[0]
        wa = lifted(f[1])
        tl = (
            torch.zeros(BLOCKS, k2.TL_POINTS, dtype=torch.int64, device=dev)
            if args.timeline
            else None
        )

        def launch(wa=wa, opt=opt, tl=tl, probe=bool(f[2]), slot=1 + i, xp=f[3]):
            return check_k2.run(
                k2, wa, scratch, reset=False, peers=peers, epoch=epoch, rank=rank,
                layer=slot, guint=False, fold=bool(args.fold), tl=tl, opt=opt, probe=probe,
                xp=xp,
            )[2]  # fmt: skip

        epoch[0].add_(1)
        key = launch()  # compile, outside any capture
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            if args.sync != 2:
                dist.all_reduce(one)  # ranks leave this together
            launch()
        # wa: the graph holds its bias's address, not the tensor
        arms.append(dict(spec=spec, g=g, tl=tl, key=key, wa=wa, meds=[], nu=0))
        if rank == 0:
            print(f"arm {spec} ready {time.time() - t_start:.0f}s", flush=True)
    pre = torch.cuda.CUDAGraph()
    with torch.cuda.graph(pre):
        if args.flush:
            junk.add_(1)
        epoch[0].add_(1)
    gs = sync_graph(rank, cpu, dev, epoch) if args.sync == 2 else None
    order = list(range(len(arms)))
    for rnd in range(args.rounds):
        for i in order + order[::-1]:
            arm, times, marks = arms[i], [], []
            for it in range(args.iters + 5):
                pre.replay()
                torch.cuda.synchronize()
                dist.barrier(group=cpu)
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                if gs is not None:
                    gs.replay()
                a.record()
                arm["g"].replay()
                b.record()
                torch.cuda.synchronize()
                if it >= 5:
                    times.append(a.elapsed_time(b) * 1e3)
                if arm["tl"] is not None and it >= 5:
                    # the launch on its own clock: us from its first CTA's start
                    # to the last CTA at each of TL_MARKS
                    t = arm["tl"].double()
                    t0 = t[:, 0][t[:, 0] > 0].min()
                    marks.append(
                        [((t[:, k].max() - t0) / 100).item() for k in TL_MARKS]
                    )
                if (
                    arm["tl"] is not None
                    and it >= args.iters
                    and rnd == args.rounds - 1
                ):
                    d = f"{args.timeline}/arm{i}"
                    os.makedirs(d, exist_ok=True)
                    torch.save(arm["tl"].cpu(), f"{d}/r{rank}_{it}.pt")
                    arm["tl"].zero_()
            arm["nu"] = k2.route_experts(scratch, arm["key"]).unique().numel()
            out = [None] * check_common.TP
            dist.all_gather_object(out, statistics.median(times), group=cpu)
            arm["meds"].append((statistics.mean(out), max(out)))
            if marks:
                med = [
                    statistics.median(m[j] for m in marks) for j in range(len(TL_MARKS))
                ]
                outm = [None] * check_common.TP
                dist.all_gather_object(outm, med, group=cpu)
                arm.setdefault("marks", []).append(
                    [statistics.mean(o[j] for o in outm) for j in range(len(TL_MARKS))]
                )
            if rank == 0:
                print(
                    f"round {rnd} arm {arm['spec']} {statistics.mean(out):.1f} "
                    f"{arm['marks'][-1][-1] if 'marks' in arm else 0:.2f} "
                    f"({time.time() - t_start:.0f}s)",
                    flush=True,
                )
    if rank == 0:
        for arm in arms:
            means = [m for m, _ in arm["meds"]]
            print(
                f"ARM {arm['spec']} experts={arm['nu']}: mean-over-ranks us "
                + " ".join(f"{m:.1f}" for m in means)
                + f" | mean {statistics.mean(means):.2f} max-rank "
                + " ".join(f"{x:.1f}" for _, x in arm["meds"]),
                flush=True,
            )
            for j, k in enumerate(TL_MARKS):
                if "marks" in arm:
                    v = [m[j] for m in arm["marks"]]
                    print(
                        f"  TL {arm['spec']} point {k:2d} ({TL_NAMES[j]}): "
                        + " ".join(f"{x:.2f}" for x in v)
                        + f" | mean {statistics.mean(v):.2f}",
                        flush=True,
                    )
    # no teardown: destroying the group after --sync graphs has hung
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
