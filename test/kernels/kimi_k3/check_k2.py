# SPDX-License-Identifier: Apache-2.0
"""The Kimi-K3 layer launch against SGLang's ops, at TP8 (RFC #43949).

Three outputs, each against the spec's bound:

* ``prefix``: o_proj, the attention-TP all-reduce and the residual add.
* ``x``: the MLP attention-residual seam, then the FFN input norm.
* ``out``: the layer output, the MoE on top of the seam.

The MoE is compared on the seam output the kernel itself produced, read back
out of its scratch. A wrong seam then cannot hide behind a MoE that agrees
with whatever it was given.

``--o-proj`` picks o_proj's format: bf16, or a per-channel FP8 one row-major
(``fp8``) or in AITER's (16, 16) preshuffle (``fp8-shuffled``), the layout
SGLang stores a Quark FP8 o_proj in for its GEMM. The FP8 reference multiplies
the same E4M3 values in fp32 and scales each row; it is scored on the k2_fp8.*
bounds, which allow the MFMA's different summation order.

Both prefix modes run. A plain layer accumulates into the prefix. A block-write
layer restarts it at the attention output. The control at the end of the file
is why that matters. Without it, a kernel that ignored the prefix would match
both references and prove nothing. So would a harness reading a stale
scratch.
"""

import argparse

import torch
from check_common import (
    BF,
    MAX_BLOCKS,
    NVB,
    ROWS,
    TP,
    all_reduce_fp32,
    cos,
    finish,
    moe_reference,
    moe_weights,
    randn,
    rel,
    rms,
    setup,
)

from sgl_amd_mono.kimi_k3.spec import NUMERICS

# A wait's deadline here: long enough that only a real stall trips it.
DEADLINE_S = 30.0


def seam_reference(core, w_o, prefix_in, blocks, nvb, w, *, reset, o_scale=None):
    """o_proj, its all-reduce and the MLP attention-residual seam, in torch.

    This mirrors AttnResidual's eager path. The sources are the ``nvb`` banked
    rows and the updated prefix. Each is scored through the score RMSNorm and
    the one-row projection. A softmax over the sources gives the mix, and the
    output RMSNorm follows. Returns (the updated prefix, the MoE input).
    """
    import torch.nn.functional as F

    if o_scale is None:
        partial = F.linear(core, w_o)
    else:  # an FP8 o_proj: the E4M3 values in fp32, each row's sum scaled
        partial = (F.linear(core.float(), w_o.float()) * o_scale).to(BF)
    attn = all_reduce_fp32(partial).float()
    # A block-write layer restarts the prefix at the attention output.
    prefix = (attn if reset else prefix_in.float() + attn).to(BF)
    rows = torch.cat([blocks[:, :nvb, :], prefix.unsqueeze(1)], dim=1)
    scores = (rms(rows, w["ares_nw"], w["eps"]) * w["ares_qk"].float()).sum(-1)
    probs = torch.softmax(scores, dim=-1)
    mixed = (probs.unsqueeze(-1) * rows.float()).sum(dim=1)
    return prefix, rms(mixed, w["in_nw"], w["out_eps"]).to(BF)


def layer_weights(rank, device):
    """The layer launch's own weights, on top of the MoE's.

    o_proj is a TP shard, so it is drawn per rank. The attention-residual
    stream and its two norms are replicated, so they have to match on every
    rank."""
    from sgl_amd_mono.kimi_k3.gfx950.stages import oproj
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN, PROJ

    gc = torch.Generator(device=device).manual_seed(23)
    gr = torch.Generator(device=device).manual_seed(200 + rank)
    w_o = randn(gr, HIDDEN, PROJ, scale=0.02)
    return {
        # a bf16 o_proj; main() swaps in an FP8 one for --o-proj fp8*
        "w_o": w_o,
        "ofmt": oproj.O_BF16,
        "w_o_store": w_o,
        "w_os": None,
        "o_scale": None,
        "core": randn(gr, ROWS, PROJ, scale=0.3),
        # The bank is allocated for every block of the model, so only its
        # first nvb rows are live: that is the production stride.
        "blocks": randn(gc, ROWS, MAX_BLOCKS, HIDDEN, scale=0.3),
        "prefix": randn(gc, ROWS, HIDDEN, scale=0.3),
        "ares_nw": (1 + randn(gc, HIDDEN, scale=0.1)).to(BF),
        "ares_qk": randn(gc, HIDDEN, scale=0.02),
        "in_nw": (1 + randn(gc, HIDDEN, scale=0.1)).to(BF),
        "eps": 1e-5,
        "out_eps": 1e-5,
    }


# o_proj quantized per row to E4M3 as Quark's per-channel FP8 is ->
# (the values, their storage in the launch's layout, the fp32 scale a row).
def fp8_o_proj(w_o, shuffled):
    from aiter.ops.shuffle import shuffle_weight

    scale = w_o.float().abs().amax(dim=1).clamp(min=1e-12) / 448.0
    q = (w_o.float() / scale[:, None]).to(torch.float8_e4m3fn)
    storage = shuffle_weight(q.clone(), (16, 16)) if shuffled else q
    return q, storage.contiguous(), scale.contiguous()


def run(
    k2,
    w,
    scratch,
    *,
    reset,
    peers,
    epoch,
    rank,
    layer,
    guint,
    fold=False,
    tl=None,
    opt=0,
    probe=False,
    xp=0,
):
    """One layer launch -> (out, the updated prefix, the build key the caller
    reads the seam output back with)."""
    key = k2.K2Build(
        tokens=ROWS,
        nblocks=NVB,
        eps=w["eps"],
        out_eps=w["out_eps"],
        reset=reset,
        guint=guint,
        ofmt=w["ofmt"],
        fold=fold,
        opt=opt,
        timeline=tl is not None,
        probe=probe,
        xp=xp,
    )
    # The kernel updates the prefix in place, so hand it a copy and keep the
    # input for the reference. Under ``fold`` it reads the input in place and
    # writes a buffer of its own.
    prefix = torch.empty_like(w["prefix"]) if fold else w["prefix"].clone()
    out = torch.empty_like(prefix)
    k2.k2_launch(
        key,
        core=w["core"],
        w_o=w["w_o_store"],
        w_os=w["w_os"],
        prefix=prefix,
        blocks=w["blocks"],
        ares_nw=w["ares_nw"],
        ares_qk=w["ares_qk"],
        in_nw=w["in_nw"],
        w_gate=w["w_gate"],
        bias=w["bias"],
        w_ld=w["w_ld"],
        w_sgu=w["w_sgu"],
        w_sd=w["w_sd"],
        w13=w["w13"],
        w13s=w["w13s"],
        w2=w["w2"],
        w2s=w["w2s"],
        ln_w=w["ln_w"],
        w_up=w["w_up_shard"],
        out=out,
        scratch=scratch,
        peers=peers.addresses,
        rank=rank,
        epoch=epoch,
        layer=layer,
        prefix_in=w["prefix"] if fold else None,
        tl=tl,
    )
    return out, prefix, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", type=int, default=50)
    ap.add_argument("--o-proj", choices=("bf16", "fp8", "fp8-shuffled"), default="bf16")
    ap.add_argument(
        "--replay-opt",
        type=int,
        default=-1,
        help="the K2Build.opt of the replayed pair of launches (-1: K2_OPT)",
    )
    ap.add_argument(
        "--opts",
        default="",
        help="comma-separated K2Build.opt values for the bit-for-bit checks (parts "
        "a / b) in place of the built-in list",
    )
    ap.add_argument(
        "--experts",
        type=int,
        default=0,
        help="N >= 16: the router's bias lifts N experts (as time_k2's), so the rows "
        "share experts: parts a / b / p at another distinct-expert count (the "
        "references of part r are not lifted)",
    )
    ap.add_argument(
        "--parts",
        default="rabp",
        help="the checks to run, a letter each (a run compiles every build it "
        "launches): r the references and the fold, a / b the OPT bits on the "
        "accumulate / reset form, p the replays",
    )
    args = ap.parse_args()

    rank, dev, cpu = setup()
    import torch.distributed as dist

    from sgl_amd_mono.common import guard
    from sgl_amd_mono.common.peer import PeerBuffer
    from sgl_amd_mono.kimi_k3.gfx950 import layer as k2
    from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HIDDEN

    # The launch runs under the guard, so the peer buffer carries the flag word
    # a rank and the epoch buffer carries the guard block. Without a deadline
    # every wait reads garbage, decides it is late and faults the GPU at 0x0.
    #
    # Size this from peer_alloc_bytes(), the same way the runner does. A buffer
    # sized for this check's own width puts the flags where the launch does not
    # read them, and the check then passes on a layout no server uses.
    peers = PeerBuffer(k2.peer_alloc_bytes(), cpu, rank, TP, dev)
    k2.init_peer(peers.bytes)
    epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=dev)
    ticks = guard.deadline_ticks(DEADLINE_S)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
    scratch = torch.zeros(k2.scratch_alloc_bytes(), dtype=torch.uint8, device=dev)
    from sgl_amd_mono.kimi_k3.gfx950.stages import oproj

    w = moe_weights(rank, dev, guint=False)
    w.update(layer_weights(rank, dev))
    if args.o_proj != "bf16":
        shuffled = args.o_proj == "fp8-shuffled"
        q, store, scale = fp8_o_proj(w_o=w["w_o"], shuffled=shuffled)
        w.update(
            ofmt=oproj.O_FP8_SHUFFLED if shuffled else oproj.O_FP8,
            w_o=q,
            w_o_store=store,
            w_os=scale,
            o_scale=scale,
        )

    fails, seen, first = [], {}, {}
    # an FP8 o_proj's prefix and seam are scored on their own bounds (spec.NUMERICS)
    seam = "k2" if args.o_proj == "bf16" else "k2_fp8"
    for tag, reset in (
        (("accumulate", False), ("reset", True)) if "r" in args.parts else ()
    ):
        epoch[0].add_(1)
        out, prefix, key = run(
            k2, w, scratch, reset=reset, peers=peers, epoch=epoch,
            rank=rank, layer=1, guint=False,
        )  # fmt: skip
        torch.cuda.synchronize()
        # the seam output the kernel wrote, out of its own scratch
        off, nbytes = k2.scratch_layout(key)["xrow"]
        xrow = scratch[off : off + nbytes].view(BF).view(ROWS, HIDDEN).clone()
        out, prefix = out.clone(), prefix.clone()
        ref_prefix, ref_x = seam_reference(
            core=w["core"],
            w_o=w["w_o"],
            prefix_in=w["prefix"],
            blocks=w["blocks"],
            nvb=NVB,
            w=w,
            reset=reset,
            o_scale=w["o_scale"],
        )
        ref_moe = moe_reference(xrow, w, rank)
        gathered = [torch.empty_like(out) for _ in range(TP)]
        dist.all_gather(gathered, out.contiguous())
        checks = {
            "finite": bool(torch.isfinite(out).all()),
            "ranks agree": all(torch.equal(gathered[0], g) for g in gathered[1:]),
            "prefix": cos(prefix, ref_prefix) > NUMERICS.bound(f"{seam}.prefix.cosine"),
            "x": cos(xrow, ref_x) > NUMERICS.bound(f"{seam}.x.cosine"),
            "out": cos(out, ref_moe) > NUMERICS.bound("k2.out.cosine")
            and rel(out, ref_moe) < NUMERICS.bound("k2.out.rel"),
        }
        if rank == 0:
            print(
                f"{args.o_proj} {tag}: prefix cos {cos(prefix, ref_prefix):.6f}  "
                f"x cos {cos(xrow, ref_x):.6f}  "
                f"out cos {cos(out, ref_moe):.6f} rel {rel(out, ref_moe):.4g}",
                flush=True,
            )
        fails += [f"{tag}/{n}" for n, ok in checks.items() if not ok]
        seen[tag] = xrow
        first[tag] = out

    # Control: the two modes read the input prefix differently, so they must
    # disagree. Without this the two checks above would pass for a kernel that
    # ignored the prefix entirely.
    if "r" in args.parts and cos(seen["accumulate"], seen["reset"]) >= NUMERICS.bound("k2.x.cosine"):  # fmt: skip
        fails.append("the two prefix modes agree, so neither check means anything")

    # The folded launch (the serving form): the seam reads the stream in place
    # and the reduce writes out + the updated prefix, which must be bit for bit
    # the unfolded launch's torch add. The input must stay untouched.
    for tag, reset in (
        (("accumulate", False), ("reset", True)) if "r" in args.parts else ()
    ):
        before = w["prefix"].clone()
        epoch[0].add_(1)
        plain, plain_prefix, _ = run(
            k2, w, scratch, reset=reset, peers=peers, epoch=epoch,
            rank=rank, layer=1, guint=False,
        )  # fmt: skip
        want, plain_prefix = (plain + plain_prefix).clone(), plain_prefix.clone()
        epoch[0].add_(1)
        folded, folded_prefix, _ = run(
            k2, w, scratch, reset=reset, peers=peers, epoch=epoch,
            rank=rank, layer=1, guint=False, fold=True,
        )  # fmt: skip
        torch.cuda.synchronize()
        ok = {
            "fold out": torch.equal(folded, want),
            "fold prefix": torch.equal(folded_prefix, plain_prefix),
            "fold input untouched": torch.equal(w["prefix"], before),
        }
        if rank == 0:
            print(
                f"fold/{tag}: " + ", ".join(f"{k} {v}" for k, v in ok.items()),
                flush=True,
            )
        fails += [f"{tag}/{n}" for n, v in ok.items() if not v]

    # The OPT_* bits, each alone and all together, against opt=0 on the served
    # form: bit for bit. A sentinel word is pushed again only two launches
    # later, so consecutive launches take layers of alternating parity.
    served = dict(fold=True, guint=False)
    if args.experts:
        assert "r" not in args.parts and 16 <= args.experts <= w["bias"].numel()
        lift = torch.arange(args.experts, device=dev) * w["bias"].numel()
        w["bias"] = w["bias"].clone()
        w["bias"][lift // args.experts] += 10.0
    bits = [
        k2.OPT_SENT, k2.OPT_PRELOAD, k2.OPT_TAG_X, k2.OPT_SENT_LATR,
        k2.OPT_SENT_FINAL, k2.OPT_SDOWN_FIRST, k2.OPT_RLOG_PARTS, k2.OPT_BATCH,
        k2.K2_OPT, k2.K2_OPT & ~k2.OPT_OPROJ_ORDER, k2.K2_OPT & ~k2.OPT_LMSQ_W1,
        k2.K2_OPT & ~k2.OPT_FAST,
        k2.K2_OPT & ~k2.OPT_EXPERTS,
        k2.OPT_O_DEAD, k2.K2_OPT & ~k2.OPT_O_DEAD,
        k2.OPT_SENT | k2.OPT_SLICE_SPLIT, k2.K2_OPT & ~k2.OPT_SLICE_SPLIT,
        k2.OPT_DOWN_STREAM, k2.K2_OPT & ~k2.OPT_DOWN_STREAM,
    ]  # fmt: skip
    if args.opts:
        bits = [int(x) for x in args.opts.split(",")]
    layer_no = 0
    for tag, reset in (("accumulate", False), ("reset", True)):
        if ("a", "b")[reset] not in args.parts:
            continue
        outs = {}
        for opt in [0] + bits:
            epoch[0].add_(1)
            layer_no += 1
            o, p, _ = run(
                k2, w, scratch, reset=reset, peers=peers, epoch=epoch,
                rank=rank, layer=layer_no, opt=opt, **served,
            )  # fmt: skip
            torch.cuda.synchronize()
            outs[opt] = (o.clone(), p.clone())
        for opt in bits:
            same = torch.equal(outs[0][0], outs[opt][0]) and torch.equal(
                outs[0][1], outs[opt][1]
            )
            if rank == 0:
                print(f"opt/{tag}: {opt} == 0 bit for bit: {same}", flush=True)
            if not same:
                fails.append(f"opt{opt}/{tag}")

    if "p" in args.parts:
        # A graph of two launches (as a step's layers alternate) under every bit,
        # replayed: each replay bit for bit the eager pair.
        def pair(opt):
            o1, _, _ = run(
                k2, w, scratch, reset=False, peers=peers, epoch=epoch,
                rank=rank, layer=1, opt=opt, **served,
            )  # fmt: skip
            o2, _, _ = run(
                k2, w, scratch, reset=False, peers=peers, epoch=epoch,
                rank=rank, layer=2, opt=opt, **served,
            )  # fmt: skip
            return o1, o2

        ropt = k2.K2_OPT if args.replay_opt < 0 else args.replay_opt
        epoch[0].add_(1)
        want = [o.clone() for o in pair(k2.K2_OPT)]
        torch.cuda.synchronize()
        if ropt != k2.K2_OPT:
            pair(ropt)  # compile, outside the capture
            torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = pair(ropt)
        ok = True
        for i in range(args.replays):
            epoch[0].add_(1)
            graph.replay()
            if i % 10 == 0 or i == args.replays - 1:
                torch.cuda.synchronize()
                ok = ok and all(torch.equal(g, x) for g, x in zip(got, want))
        if rank == 0:
            print(f"opt {ropt}: {args.replays} replays bit for bit: {ok}", flush=True)
        if not ok:
            fails.append("opt replay")

        # The captured graph replays the launch. A replay must be bit for bit what
        # the eager launch produced, which is what makes the decode graph safe.
        epoch[0].add_(1)
        eager_out, eager_prefix, _ = run(
            k2, w, scratch, reset=False, peers=peers, epoch=epoch,
            rank=rank, layer=1, guint=False,
        )  # fmt: skip
        torch.cuda.synchronize()
        eager_out, eager_prefix = eager_out.clone(), eager_prefix.clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out, graph_prefix, _ = run(
                k2, w, scratch, reset=False, peers=peers, epoch=epoch,
                rank=rank, layer=1, guint=False,
            )  # fmt: skip
        for i in range(args.replays):
            epoch[0].add_(1)
            graph.replay()
            if i % 10 == 0 or i == args.replays - 1:
                torch.cuda.synchronize()
                if not torch.equal(graph_out, eager_out):
                    fails.append(f"replay {i}: the output is not the eager one")
                    break
        torch.cuda.synchronize()
        if rank == 0:
            print(f"{args.replays} replays bit for bit: {not fails}", flush=True)

    peers.close()
    finish(fails, dev)


if __name__ == "__main__":
    main()
