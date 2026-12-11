# SPDX-License-Identifier: Apache-2.0
"""One wide-row DSA post-attention launch (``kimi_k31/gfx950/dsa_post.py``) at TP8: check and time.

o_proj -> RS + residual -> MLP AttnRes -> MoE front -> route (+ sort) / shared SiTU -> shared down.
Checks prefix_out (with OOB prefix clamping), latent, shared_out and logits against the f32 reference; the top-k
ids and weights against the launch's own logits, and the same routing on every rank; the sort against aiter's
(aux16) or SGLang's (sgl) on the launch's own ids. Checks eager launches, then one CUDA-graph replay on fresh
inputs, and times the graph with cold-L2 flushing. ``--o-fp8``: o_proj in Quark per-channel FP8 (Kimi-K3's
checkpoint), preshuffled as the launch reads it; the reference uses every rank's dequantized slice.

    python3 -m torch.distributed.run --nproc-per-node 8 test/kernels/kimi_k31/dsa_post_bench.py \
        --rows 12,24,48 --nvb-m 3 --sort aux16 --front-map --timeline

``--arms 0,3``: the ``opt`` words (``kimi_k31/opt.py``) as arms of one process on the same buffers, timed
interleaved without the L2 flush; with ``--det`` every arm's outputs are compared with the first arm's bit for
bit (as ``layer_bench``).
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from chain_bench import EPS
from gemm_coll_bench import graph_us
from layer_bench import KO, LAT, SI, TOPK, TP, E, H, rel, situ, sort_check_aux16

from sgl_amd_mono.kimi_k31.opt import OPT_GRAM_CACHE

BF = torch.bfloat16


def attn_res_f32_ref(prefix, bank, nvb, w_s, w_p, w_o):
    """AttnRes + post-attn RMSNorm with FP32 scoring matching ``attnres_row``."""
    if nvb == 0:
        mixed = prefix
    else:
        rows = torch.cat([bank[..., :nvb, :], prefix.unsqueeze(-2)], dim=-2).float()
        normed = F.rms_norm(rows, (H,), w_s.float(), EPS)
        probs = torch.softmax(normed @ w_p.float(), dim=-1)
        mixed = (probs.unsqueeze(-1) * rows).sum(dim=-2).to(BF)
    return F.rms_norm(mixed.float(), (H,), w_o.float(), EPS).to(BF)


def timeline(pl, scratch, m, rank, slots=1):
    """``slots`` > 1 (K31_TL_SLOTS=1): a record a launch slot; the last launch's is printed and K31_TL_DUMP
    saves every slot's raw ticks."""
    from sgl_amd_mono.common.plan import BLOCKS
    from sgl_amd_mono.kimi_k31.gfx950 import dsa_post as dp

    o = pl.scratch_offsets[0]["tl"]
    tl = (
        scratch[o : o + slots * BLOCKS * dp.TL_POINTS * 8]
        .view(torch.int64)
        .view(slots, BLOCKS, dp.TL_POINTS)
        .clone()
    )
    every = [torch.empty_like(tl) for _ in range(TP)]
    dist.all_gather(every, tl)
    if rank != 0:
        return
    t = torch.stack(every).cpu()
    if slots > 1 and os.environ.get("K31_TL_DUMP"):
        torch.save(t, f"{os.environ['K31_TL_DUMP']}_dsa_m{m}_slots.pt")
    t = t[:, -1]
    t0 = torch.stack([t[r, :, 0][t[r, :, 0] > 0].min() for r in range(TP)]).view(
        TP, 1, 1
    )
    t = torch.where(t > 0, t - t0, torch.full_like(t, -1))
    print(f"timeline dsa_post m {m}: mark  CTAs  first  median  last (us)", flush=True)
    for k, name in enumerate(dp.MARKS):
        v = t[..., k]
        v = v[v >= 0].double() / 100.0
        if v.numel():
            print(
                f"  {k:2d} {name:11s} {v.numel():5d} {v.min():7.1f} {v.median():7.1f} {v.max():7.1f}",
                flush=True,
            )
    ends = [t[r, :, -1].max().item() / 100.0 for r in range(TP)]
    print("  end by rank: " + " ".join(f"{e:5.1f}" for e in ends), flush=True)


def arms(args, m, rank, dev, build, half, call_one, nl, outs):
    """--arms: one launch an ``opt`` word on the same buffers; ``--passes`` timings an arm, the arms
    interleaved (us a launch, mean over ranks). Every arm's outputs are compared with the first arm's bit for
    bit: meaningful with ``--det`` (else the split-K merges differ from run to run)."""
    opts = [int(v) for v in args.arms.split(",")]
    graphs, snaps = [], []
    for o in opts:
        la, pla = build(o)
        assert pla.peer_offsets[1] <= half, o
        if o & OPT_GRAM_CACHE:
            # the launches read one bank here (run()), as a step's do: ``build(o)``'s launch fills the cache,
            # the timed one finds every snapshot's entries
            call_one(0, la)
            torch.cuda.synchronize()
            dist.barrier()
            la, pla = build(o, args.nvb_m)

        def fn(i, la=la):
            call_one(i, la)

        for i in range(nl):
            fn(i)
        torch.cuda.synchronize()
        graphs.append(graph_us(fn, nl)[0])
        torch.cuda.synchronize()
        dist.barrier()
        snaps.append([v.clone() for v in outs])
    diff = torch.tensor(
        [
            sum(
                int((a.view(torch.uint8) != b.view(torch.uint8)).sum())
                for a, b in zip(s, snaps[0])
            )
            for s in snaps
        ],
        device=dev,
    )
    dist.all_reduce(diff)
    us = torch.zeros(len(opts), args.passes, device=dev)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    reps = 20
    for p_ in range(args.passes):
        for a, g in enumerate(graphs):
            g.replay()
            torch.cuda.synchronize()
            dist.barrier()
            e0.record()
            for _ in range(reps):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            us[a, p_] = e0.elapsed_time(e1) * 1000 / (reps * nl)
    every = [torch.empty_like(us) for _ in range(TP)]
    dist.all_gather(every, us)
    mean = torch.stack(every).mean(0)
    if rank == 0:
        for a, o in enumerate(opts):
            print(
                f"arms dsa_post m {m:3d} opt {o:3d}: "
                + " ".join(f"{v:6.1f}" for v in mean[a].tolist())
                + f"  median {mean[a].median():6.1f}"
                + f"  bytes differing from arm 0 (all ranks, {len(outs)} outputs): {int(diff[a])}",
                flush=True,
            )
    return not args.det or int(diff.sum()) == 0


def run(args, m, rank, dev, cpu):
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    from sgl_amd_mono.common import guard
    from sgl_amd_mono.common.peer import PeerBuffer
    from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt
    from sgl_amd_mono.kimi_k31.gfx950 import dsa_post as dp
    from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf
    from sgl_amd_mono.kimi_k31.wide import cfg_rows

    nl, nf, nbk, nvm = args.launches, args.nf, args.nbk, args.nvb_m
    tl_slots = (nl if os.environ.get("K31_TL_SLOTS") else 1) if args.timeline else 0
    sl = H // TP
    cols = slice(rank * sl, (rank + 1) * sl)
    col0 = 2 * rank * sl

    def tiles(opt):
        """(o_proj, front, shared down) tiles of option word ``opt`` (its tile-config bits)."""
        return tuple(
            Gemm(*(int(v) for v in c.split(":"))) for c in cfg_rows(m, args.L, opt)[2:]
        )

    go, gf, gs = tiles(args.opt)
    # OPT_GRAM_CACHE: the checked launch finds nothing cached (right on any inputs)
    any_gc = any(
        int(o) & OPT_GRAM_CACHE
        for o in [args.opt] + (args.arms.split(",") if args.arms else [])
    )
    # every arm's launch shares the buffers: the largest half, scratch and counter block of them all
    arm_tiles = [(go, gf, gs)] + [
        tiles(int(o)) for o in (args.arms.split(",") if args.arms else [])
    ]
    arm_pls = [
        dp.plan(
            m,
            o_,
            f_,
            s_,
            nf,
            nvm,
            tl_slots,
            nbk=nbk,
            gram_cache=any_gc,
            tail_groups=dp.tail_groups(m, f_, s_, nf, args.sort, int(o)),
        )[0]
        for (o_, f_, s_), o in zip(
            arm_tiles, [args.opt] + (args.arms.split(",") if args.arms else [])
        )
    ]
    half_bytes = max(p.peer_offsets[1] for p in arm_pls)
    n_sgu = nf - mf.E_R - mf.L_R
    front_rows = (
        (n_sgu + rank * mf.E_R, n_sgu + mf.E + rank * mf.L_R, 0)
        if args.front_map
        else None
    )

    def build(opt, gc=0):
        return dp.dsa_post(
            m,
            *tiles(opt),
            nf,
            half_bytes=half_bytes,
            nvb_m=nvm,
            nbk=nbk,
            launches=nl,
            eps=EPS,
            timeline=("slots" if tl_slots > 1 else True) if args.timeline else False,
            front_rows=front_rows,
            sort=args.sort,
            o_fmt=wfmt.FP8_SHUFFLED if args.o_fp8 else wfmt.BF16,
            opt=opt,
            gram_cached=gc,
        )

    launch, pl = build(args.opt)
    half = half_bytes
    peers = PeerBuffer(2 * half + guard.FLAG_BYTES, cpu, rank, TP, dev)
    peers.bytes.zero_()
    scr_pb = PeerBuffer(max(p.scratch_bytes() for p in arm_pls), cpu, rank, 1, dev)
    scratch = scr_pb.bytes
    scratch.zero_()
    epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=dev)
    ticks = guard.deadline_ticks(120.0)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    torch.manual_seed(1000 + m)
    valid_m = max(1, m - args.pfx_short)
    cores_all = [
        torch.randn(m, TP * KO, dtype=BF, device=dev) / (KO**0.5) for _ in range(nl)
    ]
    wo_all = [
        torch.randn(H, TP * KO, dtype=BF, device=dev) / (KO**0.5) for _ in range(nl)
    ]
    pfx_full = [torch.randn(valid_m, H, dtype=BF, device=dev) * 0.5 for _ in range(nl)]
    bank_full = [torch.randn(m, nbk, H, dtype=BF, device=dev) * 0.5 for _ in range(nl)]
    w_s = [torch.randn(H, dtype=BF, device=dev) * 0.5 + 1.0 for _ in range(nl)]
    w_p = [torch.randn(H, dtype=BF, device=dev) * 0.1 for _ in range(nl)]
    w_ln = [torch.randn(H, dtype=BF, device=dev) * 0.5 + 1.0 for _ in range(nl)]
    w_router = [torch.randn(E, H, dtype=BF, device=dev) / (H**0.5) for _ in range(nl)]
    w_down = [torch.randn(LAT, H, dtype=BF, device=dev) / (H**0.5) for _ in range(nl)]
    w_sgu = [
        torch.randn(TP * 2 * SI, H, dtype=BF, device=dev) / (H**0.5) for _ in range(nl)
    ]
    w_sd_all = [
        torch.randn(H, TP * SI, dtype=BF, device=dev) / (SI**0.5) for _ in range(nl)
    ]
    bias = [torch.randn(E, dtype=torch.float32, device=dev) * 0.05 for _ in range(nl)]
    for i in range(nl):
        if args.det:
            # both split-K GEMMs get zeros past their first K piece (o_proj's weight columns of every rank,
            # the seam's norm weight): the other pieces add exact zeros, so the merges no longer depend on
            # the order the pieces arrive in and a launch's outputs are the same bits every run
            wo_all[i].view(H, TP, KO)[:, :, KO // go.ks :] = 0
            w_ln[i][H // gf.ks :] = 0
        if args.ties:
            # a zero MoE front input and no bias: every expert's key is the same, the tie order alone picks
            w_ln[i].zero_()
            bias[i].zero_()

    cores = [c[:, rank * KO : (rank + 1) * KO].contiguous() for c in cores_all]
    wo = [w[:, rank * KO : (rank + 1) * KO].contiguous() for w in wo_all]
    wo_s = [None] * nl
    if args.o_fp8:

        def quant(w):  # [H, KO] bf16 -> Quark per-channel FP8 and its fp32 row scale
            s = (w.float().abs().amax(dim=1) / 448.0).clamp(min=1e-12)
            q = (w.float() / s[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return q.contiguous(), s.contiguous()

        for i in range(nl):
            parts = [quant(wo_all[i][:, r * KO : (r + 1) * KO]) for r in range(TP)]
            # the f32 reference sees what every rank's FP8 slice holds (the launch scales
            # its fp32 accumulator, so no bf16 rounding of the weight)
            wo_all[i] = torch.cat([q.float() * s[:, None] for q, s in parts], dim=1)
            wo[i] = wfmt.preshuffle_fp8(parts[rank][0])
            wo_s[i] = parts[rank][1]
    bank = [b[:, :, cols].contiguous() for b in bank_full]
    cw_m = [(s.float() * p.float()).contiguous() for s, p in zip(w_s, w_p)]
    w_sd = [w[:, rank * SI : (rank + 1) * SI].contiguous() for w in w_sd_all]

    if args.front_map:
        wf = [
            torch.cat(
                [
                    sg[rank * n_sgu : (rank + 1) * n_sgu],
                    wr,
                    wd,
                ],
                dim=0,
            ).contiguous()
            for sg, wr, wd in zip(w_sgu, w_router, w_down)
        ]
    else:
        wf = [
            torch.cat(
                [
                    wr[rank * mf.E_R : (rank + 1) * mf.E_R],
                    wd[rank * mf.L_R : (rank + 1) * mf.L_R],
                    sg[rank * n_sgu : (rank + 1) * n_sgu],
                ],
                dim=0,
            ).contiguous()
            for sg, wr, wd in zip(w_sgu, w_router, w_down)
        ]

    pout = [torch.zeros(m, H, dtype=BF, device=dev) for _ in range(nl)]
    flat = [torch.ones(m * (LAT + H), dtype=BF, device=dev) for _ in range(nl)]
    moe_out = [f[: m * LAT].view(m, LAT) for f in flat]
    sh_out = [f[m * LAT :].view(m, H) for f in flat]
    lat_out = [torch.zeros(m, LAT, dtype=BF, device=dev) for _ in range(nl)]
    tk_ids = [torch.zeros(m, TOPK, dtype=torch.int32, device=dev) for _ in range(nl)]
    tk_w = [torch.zeros(m, TOPK, dtype=torch.float32, device=dev) for _ in range(nl)]
    logits = [torch.zeros(m, E, dtype=torch.float32, device=dev) for _ in range(nl)]
    acc_o = torch.zeros(m * H, dtype=BF, device=dev)
    cnt = torch.zeros(
        max(dp.counters(m, o_, f_, nf) for o_, f_, _ in arm_tiles),
        dtype=torch.int32,
        device=dev,
    )
    if args.sort:
        sortb = [
            torch.zeros(
                mf.sort_layout(m, args.sort)["nbytes"], dtype=torch.uint8, device=dev
            )
            for _ in range(nl)
        ]
        for sb in sortb:
            mf.sort_init(sb, m, args.sort)
    else:
        sortb = [torch.zeros(256, dtype=torch.uint8, device=dev) for _ in range(nl)]

    def call_one(i, launch=launch):
        pfx_bytes = pfx_full[i].shape[0] * H * 2 - col0
        _run_compiled(
            launch,
            cores[i].data_ptr(),
            wo[i].data_ptr(),
            0 if wo_s[i] is None else wo_s[i].data_ptr(),  # a bf16 o_proj has no scale
            pfx_full[i].data_ptr() + col0,
            pout[i].data_ptr() + col0,
            bank[i].data_ptr(),
            cw_m[i].data_ptr(),
            w_ln[i].data_ptr(),
            wf[i].data_ptr(),
            acc_o.data_ptr(),
            bias[i].data_ptr(),
            lat_out[i].data_ptr(),
            tk_ids[i].data_ptr(),
            tk_w[i].data_ptr(),
            w_sd[i].data_ptr(),
            sh_out[i].data_ptr(),
            moe_out[i].data_ptr(),
            logits[i].data_ptr(),
            cnt.data_ptr(),
            scratch.data_ptr(),
            peers.addresses.data_ptr(),
            rank,
            epoch.data_ptr(),
            i,
            pfx_bytes,
            sortb[i].data_ptr(),
            torch.cuda.current_stream(),
        )

    def make_refs():
        refs = []
        for i in range(nl):
            pfx_pad = torch.zeros(m, H, dtype=BF, device=dev)
            pfx_pad[:valid_m] = pfx_full[i]
            o_ref = cores_all[i].float() @ wo_all[i].float().T
            p_ref = (o_ref + pfx_pad.float()).to(BF)
            x_ref = attn_res_f32_ref(p_ref, bank_full[i], nvm, w_s[i], w_p[i], w_ln[i])
            logits_ref = x_ref.float() @ w_router[i].float().T
            lat_ref = (x_ref.float() @ w_down[i].float().T).to(BF)
            sgu_r = (
                x_ref.float() @ w_sgu[i][rank * n_sgu : (rank + 1) * n_sgu].float().T
            ).to(BF)
            h_r = situ(sgu_r[:, :SI], sgu_r[:, SI:])
            sh_ref = (h_r.float() @ w_sd[i].float().T).to(BF)
            refs.append((p_ref, lat_ref, sh_ref, logits_ref))
        return refs

    if args.sort == "sgl":
        from layer_bench import sort_check

    def check(refs, st):
        """Check this repetition's outputs of every launch against refs, into st."""
        bad_ids = 0
        for i in range(nl):
            p_ref, lat_ref, sh_ref, logits_ref = refs[i]
            sig_own = torch.sigmoid(logits[i])
            _, own_idx = torch.topk(sig_own + bias[i], TOPK, dim=-1)

            st["p"] = max(st["p"], rel(pout[i][:, cols], p_ref[:, cols]))
            st["lat"] = max(st["lat"], rel(lat_out[i], lat_ref))
            st["sh"] = max(st["sh"], rel(sh_out[i], sh_ref))
            st["lg"] = max(st["lg"], rel(logits[i], logits_ref))
            # the launch's ids must be a top-k of its own scores; at an exact tie on the
            # k-th score either expert is one (the launch and torch.topk break it apart)
            sc = sig_own + bias[i]
            kth = sc.gather(-1, own_idx).min(-1, keepdim=True).values
            ids = tk_ids[i].long()
            # an out-of-range id fails its row; clamped only to gather it here
            in_range = ((ids >= 0) & (ids < E)).all(-1)
            bad_ids += int((~in_range).sum())
            ids = ids.clamp(0, E - 1)
            mine = sc.gather(-1, ids)
            ids_s = ids.sort(-1).values
            distinct = (ids_s.diff(dim=-1) != 0).all(-1)
            above = (sc > kth).sum(-1) == (mine > kth).sum(-1)
            top_ok = in_range & (mine >= kth).all(-1) & above & distinct
            st["own"] += int((~top_ok).sum())
            mine_w = sig_own.gather(-1, ids)
            st["own_w"] = max(
                st["own_w"], rel(tk_w[i], mine_w / mine_w.sum(-1, keepdim=True))
            )
            # every rank must route a row to the same experts, a tie broken the same way
            ids_0 = ids_s.clone()
            dist.broadcast(ids_0, src=0)
            st["route"] += int((ids_s != ids_0).any(-1).sum())
        # the sort validators index with the raw ids: skip them on every rank when any
        # rank saw an out-of-range id (that rank already fails on it)
        bad = torch.tensor([bad_ids], dtype=torch.int64, device=dev)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if int(bad.item()):
            st["sort_skipped"] += bool(args.sort)
            return
        if args.sort == "aux16":
            st["sort"] += sort_check_aux16(m, nl, tk_ids, tk_w, moe_out, sortb, rank)
        elif args.sort == "sgl":
            st["sort"] += sort_check(m, nl, tk_ids, tk_w, lat_out, moe_out, sortb, rank)

    def verdict(st):
        """The worst rank's errors of one phase (eager or replay) and whether they pass."""
        worst = torch.tensor(
            [st["p"], st["lat"], st["sh"], st["lg"], st["own_w"]],
            dtype=torch.float64,
            device=dev,
        )
        counts = torch.tensor(
            [st["own"], st["route"], st["sort"], st["sort_skipped"]],
            dtype=torch.int64,
            device=dev,
        )
        dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        dist.all_reduce(counts, op=dist.ReduceOp.MAX)
        e = dict(zip(("p", "lat", "sh", "lg", "own_w"), worst.tolist()))
        keys = ("own", "route", "sort", "sort_skipped")
        e.update(zip(keys, (int(c) for c in counts.tolist())))
        ok = (
            max(e["p"], e["lat"], e["sh"], e["lg"]) < 2e-2
            and e["own_w"] < 1e-5
            and e["own"] == e["route"] == e["sort"] == e["sort_skipped"] == 0
        )
        return e, ok

    phases = {}
    eager = dict(
        p=0.0,
        lat=0.0,
        sh=0.0,
        lg=0.0,
        own_w=0.0,
        own=0,
        route=0,
        sort=0,
        sort_skipped=0,
    )

    def fresh_inputs(seed):
        """New o_proj inputs and prefixes in the tensors the launch (and graph) reads."""
        torch.manual_seed(seed)
        for i in range(nl):
            cores_all[i].copy_(torch.randn_like(cores_all[i]) / (KO**0.5))
            cores[i].copy_(cores_all[i][:, rank * KO : (rank + 1) * KO])
            pfx_full[i].copy_(torch.randn_like(pfx_full[i]) * 0.5)

    for rep in range(args.reps_check):
        # each repetition on new inputs: a launch that skips a write keeps the last
        # repetition's outputs and fails (a small stale region can stay under rel-L2)
        if rep:
            fresh_inputs(3000 + m * 31 + rep)
        refs = make_refs()
        for mo in moe_out:
            mo.fill_(1.0)
        epoch[0] += 1
        for i in range(nl):
            call_one(i)
        torch.cuda.synchronize()
        dist.barrier()
        check(refs, eager)
    phases["eager"] = verdict(eager)

    # Time in CUDA graph with optional L2 flush
    flush = (
        torch.empty(args.flush << 20, dtype=torch.uint8, device=dev)
        if args.flush
        else None
    )

    def step_fn(idx):
        if idx == 0:
            epoch[0] += 1
        if flush is not None:
            flush.add_(1)
        call_one(idx)

    graph, us = graph_us(step_fn, nl)
    # One more replay on fresh inputs (the same tensors the graph reads): a replay that skips
    # a launch keeps the previous inputs' outputs and fails here; a small stale region can
    # stay under the rel-L2 bounds, and a sort field that does not change is not covered.
    fresh_inputs(5000 + m)
    for mo in moe_out:
        mo.fill_(1.0)
    refs = make_refs()
    torch.cuda.synchronize()
    dist.barrier()
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    replay = dict(
        p=0.0,
        lat=0.0,
        sh=0.0,
        lg=0.0,
        own_w=0.0,
        own=0,
        route=0,
        sort=0,
        sort_skipped=0,
    )
    check(refs, replay)
    phases["replay"] = verdict(replay)
    ok = all(phase_ok for _, phase_ok in phases.values())
    if rank == 0:
        for name, (e, phase_ok) in phases.items():
            print(
                f"dsa_post m {m:3d} nvb {nvm} pfx_short {args.pfx_short} "
                f"o_proj {'fp8' if args.o_fp8 else 'bf16'} {name:6s} "
                f"rel_l2 pout {e['p']:.2e} lat {e['lat']:.2e} sh {e['sh']:.2e} "
                f"logits {e['lg']:.2e} own_w {e['own_w']:.1e} own_diff {e['own']} "
                f"route_diff {e['route']} sort_bad {e['sort']}"
                + (
                    f" (sort check skipped in {e['sort_skipped']} reps: bad ids)"
                    if e["sort_skipped"]
                    else ""
                )
                + "  "
                + ("PASS" if phase_ok else "FAIL"),
                flush=True,
            )
        print(
            f"dsa_post m {m:3d} o_proj {'fp8' if args.o_fp8 else 'bf16'} "
            f"us: {us:5.1f}  " + ("PASS" if ok else "FAIL"),
            flush=True,
        )
    if args.timeline:
        timeline(pl, scratch, m, rank, tl_slots)
    if args.dump:
        # the last replay's outputs, for a bit-for-bit comparison between builds (--det)
        torch.save(
            {
                k: torch.stack([t.cpu() for t in v])
                for k, v in dict(
                    pout=pout,
                    flat=flat,
                    lat_out=lat_out,
                    tk_ids=tk_ids,
                    tk_w=tk_w,
                    logits=logits,
                    # past 64 rows the aux16 sort scatters an expert's pairs in the order its atomics land
                    **(
                        {"sort": sortb}
                        if args.sort
                        and not (args.sort == "aux16" and m > mf.SORT_MAX_ROWS)
                        else {}
                    ),
                ).items()
            },
            f"{args.dump}_m{m}_r{rank}.pt",
        )
    if args.arms:
        outs = [*pout, *flat, *lat_out, *tk_ids, *tk_w, *logits]
        if args.sort and not (args.sort == "aux16" and m > mf.SORT_MAX_ROWS):
            # past 64 rows the aux16 sort scatters an expert's pairs in the order its atomics land
            outs += sortb
        if any_gc:
            # one bank for every launch, as in a step (a row's Gram cache holds one bank's entries)
            for b_ in bank[1:]:
                b_.copy_(bank[0])
        ok &= arms(args, m, rank, dev, build, half, call_one, nl, outs)
    peers.close()
    scr_pb.close()
    dist.barrier()
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", default=None)
    p.add_argument("--L", type=int, default=6)
    p.add_argument("--nf", type=int, default=2096)
    p.add_argument("--nbk", type=int, default=8)
    p.add_argument("--nvb-m", type=int, default=3)
    p.add_argument("--launches", type=int, default=8)
    p.add_argument("--reps-check", type=int, default=3)
    p.add_argument("--pfx-short", type=int, default=0)
    p.add_argument("--flush", type=int, default=256)
    p.add_argument("--front-map", action="store_true")
    p.add_argument("--timeline", action="store_true")
    p.add_argument("--sort", default=None, choices=(None, "sgl", "aux16"))
    p.add_argument("--o-fp8", action="store_true")
    p.add_argument("--opt", type=int, default=0, help="kimi_k31.opt bits")
    p.add_argument(
        "--dump",
        default="",
        help="save the last replay's outputs to <dump>_m<rows>_r<rank>.pt",
    )
    p.add_argument(
        "--arms", default="", help="opt words timed against each other, e.g. 0,3"
    )
    p.add_argument("--passes", type=int, default=6, help="timings an arm (--arms)")
    p.add_argument(
        "--det",
        action="store_true",
        help="inputs that make the launch's outputs the same bits every run (--arms then fails on any "
        "byte an arm's outputs differ in)",
    )
    p.add_argument(
        "--ties",
        action="store_true",
        help="every router key equal (zero front input and bias): the top-k's tie order decides every pick",
    )
    args = p.parse_args()
    if args.reps_check < 1:
        p.error("--reps-check must be at least 1: the eager check would not run")
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    cpu = dist.new_group(backend="gloo")
    dev = torch.device("cuda", rank)
    all_ok = True
    rows_list = (
        [int(v) for v in args.rows.split(",")]
        if args.rows is not None
        else [2 * args.L, 4 * args.L, 8 * args.L]
    )
    for m in rows_list:
        all_ok &= bool(run(args, m, rank, dev, cpu))
    dist.destroy_process_group()
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
