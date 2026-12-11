# SPDX-License-Identifier: Apache-2.0
"""Kernel-only time of a Kimi-K3 attention front, one GPU, synthetic weights:
K1 (``kda_pre``, a KDA layer) or the MLA front (``mla_pre``, a DSA layer).

    python test/kernels/kimi_k3/time_front.py --kind k1 --rows 8 --timeline
    python test/kernels/kimi_k3/time_front.py --kind mla --rows 8 --timeline

Neither launch has peer traffic, so one process times it. As ``time_k2.py``:
each iteration bumps the step epoch, optionally writes a ``--flush`` MB buffer
first (1024 evicts L2 and MALL: serving reads a layer's weights cold), and
times one graph replay of the launch with events. ``--timeline`` builds the
launch with its stage stamps and prints, a stamp, how many CTAs passed it and
the first / median / last of them in us from the launch's first stamp (the
median over the timed replays); ``--dump`` saves every CTA's raw stamps. The
MLA front's timeline is by CTA role, since its roles stamp different things at
the same point; ``--qn 1`` times the MLA front with its absorb.
"""

import argparse
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import check_common  # noqa: E402

EPS = 1e-5
BF = torch.bfloat16
K1_MARKS = (
    "start", "slice", "gate", "mix", "x, w issued", "gemv MFMAs", "PROJ out", "kda staged",
    "front inputs", "front", "recur", "norm",
)  # fmt: skip
MLA_MARKS = (
    "start", "slice / x seen", "gate / x in LDS", "mix / stage-1 dot", "stage 1",
    "stage 2", "q latent in LDS", "end",
)  # fmt: skip
# the MLA front's CTA roles: the seam CTAs (38 then run a stage-1 group, 18
# three stage-2 groups), the stage-1 CTAs (the q groups', then the others' with
# one and with two stage-2 groups; the last one also the kv norm)
MLA_ROLES = (
    ("seam, stage 1", 0, 38), ("seam, 3 x stage 2", 38, 56),
    ("stage 1 q, 2 x stage 2", 56, 152), ("stage 1, stage 2", 152, 205),
    ("stage 1, 2 x stage 2", 205, 255), ("kv norm", 255, 256),
)  # fmt: skip


def k1_launcher(args, dev, scratch, epoch, tl):
    import test_kimi_k3_k1 as k1_test

    from sgl_amd_mono.kimi_k3.gfx950.attention import kda

    k1_test.REQS, k1_test.QLEN = 1, args.rows
    case = k1_test.K1Case(dev, num_acc=1, ring_len=args.rows if args.ring else 0)
    key = kda.KdaPreBuild(
        tokens=case.S,
        qlen=case.L,
        nblocks=check_common.NVB,
        delta=False,
        state_len=case.state_len,
        eps=EPS,
        out_eps=EPS,
        onorm_eps=EPS,
        timeline=tl is not None,
        ring=bool(args.ring),
        wfmt=kda.W_BF16_TILED if args.tiled else kda.W_BF16,
    )
    if args.tiled:
        from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt

        case.w_store = wfmt.tile_bf16(case.w_store)

    def launch():
        kda.kda_pre(
            key,
            prefix=case.prefix,
            delta=None,
            blocks=case.blocks,
            ares_nw=case.ares_nw,
            ares_qk=case.ares_qk,
            in_nw=case.in_nw,
            w_in=case.w_store,
            w_in_scale=case.w_scale,
            w_fb=case.w_fb,
            conv_w=case.conv_w,
            conv_state=case.conv_state,
            a_log=case.a_log,
            dt_bias=case.dt_bias,
            on_w=case.on_w,
            rstate=case.rstate,
            st_idx=case.st_idx,
            num_acc=case.num_acc_t,
            core_out=case.core_out,
            scratch=scratch,
            layer=1,
            epoch=epoch,
            tl=tl,
            ring=case.ring,
        )

    return launch, kda.TL_POINTS, K1_MARKS


def mla_weights(mp, dev):
    g = torch.Generator(device=dev).manual_seed(11)
    h = 7168

    def r(*shape, scale):
        return check_common.randn(g, *shape, scale=scale)

    return {
        "ares_nw": 1 + r(h, scale=0.1),
        "ares_qk": r(h, scale=0.02),
        "in_nw": 1 + r(h, scale=0.1),
        "w_qkv": r(mp.LATW, h, scale=0.02),
        "w_g": r(mp.GATE, h, scale=0.02),
        "w_k": r(mp.IK, h, scale=0.02),
        "w_p": r(mp.IW, h, scale=0.02),
        "w_qb": r(mp.QB, mp.QL, scale=0.03),
        "w_iq": r(mp.IQ, mp.QL, scale=0.03),
        "q_nw": 1 + r(mp.QL, scale=0.1),
        "kv_nw": 1 + r(mp.KV, scale=0.1),
    }


def mla_launcher(args, dev, scratch, epoch, tl):
    from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp

    rows = args.rows
    w = mla_weights(mp, dev)
    g = torch.Generator(device=dev).manual_seed(12)
    prefix = check_common.randn(g, rows, mp.HIDDEN, scale=0.3)
    blocks = check_common.randn(g, rows, check_common.MAX_BLOCKS, mp.HIDDEN, scale=0.3)
    key = mp.MlaPreBuild(
        tokens=rows,
        nblocks=check_common.NVB,
        eps=EPS,
        out_eps=EPS,
        timeline=tl is not None,
        qn=bool(args.qn),
        tiled=bool(args.tiled),
    )
    if args.tiled:
        from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt

        for name in ("w_qkv", "w_g", "w_k", "w_p", "w_qb", "w_iq"):
            w[name] = wfmt.tile_bf16(w[name])
    if args.qn:  # the absorb's weight, as the spec lays it out
        w["w_kc"] = check_common.randn(g, mp.NHQ * mp.KV, mp.QN, scale=0.05)

    def z(n):
        return torch.zeros(rows, n, dtype=BF, device=dev)

    out = {
        "q": z(mp.QB),
        "latent": z(mp.KV + mp.ROPE),
        "k_nope": z(mp.KV),
        "q_lora": z(mp.QL),
        "gate": z(mp.GATE),
        "idx_q": z(mp.IQ),
        "idx_k": z(mp.IK),
        "idx_w": z(mp.IW),
    }
    if args.qn:
        out["qn"] = torch.zeros(rows, mp.NHQ, mp.KV, dtype=BF, device=dev)

    def launch():
        mp.mla_pre_launch(
            key, prefix=prefix, blocks=blocks, w=w, out=out, scratch=scratch,
            layer=3, epoch=epoch, tl=tl,
        )  # fmt: skip

    return launch, mp.TL_POINTS, MLA_MARKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("k1", "mla"), required=True)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument(
        "--flush",
        type=int,
        default=1024,
        help="MB written before each launch, 0 = warm",
    )
    ap.add_argument(
        "--ring",
        action="store_true",
        help="K1 with the ReplaySSM ring (no state a token written)",
    )
    ap.add_argument(
        "--tiled",
        action="store_true",
        help="K1's in_proj / the MLA front's stage 1-2 weights in wfmt.BF16_TILED",
    )
    ap.add_argument(
        "--qn", type=int, default=0, help="1: the MLA front with its absorb (stage 3)"
    )
    ap.add_argument(
        "--timeline", action="store_true", help="a timeline build; print its stamps"
    )
    ap.add_argument(
        "--dump",
        default="",
        help="save the raw stamps [replay, CTA, point] and the replays' times here",
    )
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    from sgl_amd_mono.common.plan import BLOCKS
    from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
    from sgl_amd_mono.kimi_k3.gfx950.attention import kda
    from sgl_amd_mono.kimi_k3.gfx950.attention import mla_pre as mp

    torch.cuda.set_device(args.device)
    dev = torch.device("cuda", args.device)
    # the scratch every launch shares on a rank, as the runner's
    scratch = torch.zeros(k2.scratch_alloc_bytes(), dtype=torch.uint8, device=dev)
    epoch = torch.ones(1, dtype=torch.int32, device=dev)
    points = kda.TL_POINTS if args.kind == "k1" else mp.TL_POINTS
    tl = (
        torch.zeros(BLOCKS, points, dtype=torch.int64, device=dev)
        if args.timeline
        else None
    )
    make = k1_launcher if args.kind == "k1" else mla_launcher
    launch, points, marks = make(args, dev, scratch, epoch, tl)
    junk = torch.empty(max(args.flush, 1) << 20, dtype=torch.uint8, device=dev)

    launch()  # compile, outside any capture
    torch.cuda.synchronize()
    pre, g = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(pre):
        if args.flush:
            junk.add_(1)
        epoch.add_(1)
    with torch.cuda.graph(g):
        launch()
    times, dumps = [], []
    for it in range(args.iters + 5):
        if tl is not None:
            tl.zero_()
        pre.replay()
        torch.cuda.synchronize()
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        if it >= 5:
            times.append(a.elapsed_time(b) * 1e3)
            if tl is not None:
                dumps.append(tl.cpu().clone())
    print(
        f"{args.kind} rows={args.rows} flush={args.flush}MB"
        f"{' ring' if args.ring else ''}{' qn' if args.qn else ''}"
        f"{' (timeline build)' if tl is not None else ''}: median "
        f"{statistics.median(times):.1f} us, min {min(times):.1f}",
        flush=True,
    )
    if tl is None:
        return
    # ticks of the 100 MHz device clock -> us from the launch's first stamp
    t = torch.stack(dumps).double()  # [replay, CTA, point]
    if args.dump:
        torch.save({"stamps": t, "us": torch.tensor(times)}, args.dump)
    t0 = torch.where(t[:, :, 0] > 0, t[:, :, 0], torch.inf).amin(dim=1)
    rel = (t - t0.view(-1, 1, 1)) / 100.0
    # the launch's roles (CTA ranges) stamp different things at the same point
    roles = MLA_ROLES if args.kind == "mla" else (("all", 0, BLOCKS),)
    for role, lo, hi in roles:
        print(f"{role:<19s} CTAs   first  median    last (us)", flush=True)
        for k in range(points):
            seen = t[:, lo:hi, k] > 0
            n = int(seen.sum(dim=1).median())
            if n == 0:
                continue
            v = torch.where(seen, rel[:, lo:hi, k], torch.nan)
            first = torch.nanmedian(torch.where(seen, v, torch.inf).amin(dim=1)).item()
            last = torch.nanmedian(torch.where(seen, v, -torch.inf).amax(dim=1)).item()
            mid = torch.nanmedian(torch.nanmedian(v, dim=1).values).item()
            print(
                f"{k:2d} {marks[k]:<16s} {n:4d} {first:7.1f} {mid:7.1f} {last:7.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
