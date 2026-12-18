# SPDX-License-Identifier: Apache-2.0
"""GPU kernel parity tests for Ergo fused global FP8-KV attention."""

import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    pytest.skip("requires ROCm GPU", allow_module_level=True)

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common.sync import Mailbox, sreg
from sgl_amd_mono.ergo.gfx950 import layout as L
from sgl_amd_mono.ergo.gfx950.base import BLOCKS, THREADS, pair_layout
from sgl_amd_mono.ergo.gfx950.layer import step_tag
from sgl_amd_mono.ergo.gfx950.ops import CM_DEV, ld, st
from sgl_amd_mono.ergo.gfx950.stages import global_attn as GA


def _ref_global(q, ke, ve, kc_fp8, vc_fp8, qo_indptr, kv_indptr, kv_indices, scale):
    _, h_q, _ = q.shape
    h_kv = ke.shape[1]
    gqa = h_q // h_kv
    out = torch.zeros_like(q)
    for b in range(qo_indptr.numel() - 1):
        qs, qe = qo_indptr[b].item(), qo_indptr[b + 1].item()
        l_ext = qe - qs
        if l_ext == 0:
            continue
        rs, re = kv_indptr[b].item(), kv_indptr[b + 1].item()
        p_len = re - rs
        slots = kv_indices[rs:re]
        kp = kc_fp8[slots].to(torch.bfloat16).float()
        vp = vc_fp8[slots].to(torch.bfloat16).float()
        k_all = torch.cat([kp, ke[qs:qe].float()], dim=0)
        v_all = torch.cat([vp, ve[qs:qe].float()], dim=0)
        q_pos = torch.arange(l_ext, device=q.device)[:, None] + p_len
        k_pos = torch.arange(p_len + l_ext, device=q.device)[None, :]
        vis = k_pos <= q_pos
        for h in range(h_q):
            kvh = h // gqa
            scores = (q[qs:qe, h].float() @ k_all[:, kvh].T) * scale
            scores = scores.masked_fill(~vis, float("-inf"))
            out[qs:qe, h] = (torch.softmax(scores, dim=-1) @ v_all[:, kvh]).to(
                torch.bfloat16
            )
    return out


def _build_global_test(s: int, tp: int, scale: float):
    lay = pair_layout([("af", GA.stage_a_ctas(s, tp)), ("cf", GA.stage_b_ctas(s, tp))])
    for name, nb in (
        ("apart", GA.apart_bytes(s, tp)),
        ("apart_ml", GA.apart_ml_bytes(s, tp)),
        ("corebuf", GA.corebuf_bytes(s, tp)),
    ):
        cur = max(o + n for o, n in lay.values())
        lay |= pair_layout([(name, nb // 8)], 16, cur)
    scr_bytes = max(o + n for o, n in lay.values())

    @fx.struct
    class GLds:
        gattn: fx.Array[fx.Int32, GA.global_lds_words(), 16]

    @flyc.kernel(name=f"test_gattn_tp{tp}_s{s}", known_block_size=[THREADS, 1, 1])
    def ktest(
        q_in: Int64,
        k_in: Int64,
        v_in: Int64,
        k_cache_in: Int64,
        v_cache_in: Int64,
        qo_indptr: Int64,
        kv_indptr: Int64,
        kv_indices: Int64,
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
        out_ptr: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lds = fx.SharedAllocator().allocate(GLds).peek()
        mb = Mailbox(step_tag(epoch, layer))
        c = {
            "S": s,
            "tp": tp,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "put": mb.put,
            "poll": mb.poll,
            "gattn_lds": lds.gattn.ptr,
            "global_scale_log2e": scale * GA.LOG2E,
            "args": {
                "q_in": q_in,
                "k_in": k_in,
                "v_in": v_in,
                "k_cache_in": k_cache_in,
                "v_cache_in": v_cache_in,
                "qo_indptr": qo_indptr,
                "kv_indptr": kv_indptr,
                "kv_indices": kv_indices,
            },
        }
        for r in ("af", "cf"):
            c[r] = sreg(scratch, lay[r][0], r)
        for b in ("apart", "apart_ml", "corebuf"):
            c[b] = scratch + fx.Int64(lay[b][0])
        GA.run_global_attn(c)
        if bid == 0:
            words = s * L.qh(tp) * 128 // 2
            for i in range((words + THREADS - 1) // THREADS):
                idx = tid + i * THREADS
                if idx < words:
                    st(out_ptr, idx, ld(c["corebuf"], idx, fx.Int32, 1, cm=CM_DEV))

    @flyc.jit
    def launch(
        q_in: Int64,
        k_in: Int64,
        v_in: Int64,
        k_cache_in: Int64,
        v_cache_in: Int64,
        qo_indptr: Int64,
        kv_indptr: Int64,
        kv_indices: Int64,
        scratch: Int64,
        epoch: Int64,
        layer: Int32,
        out_ptr: Int64,
        stream: fx.Stream,
    ):
        ktest(
            q_in,
            k_in,
            v_in,
            k_cache_in,
            v_cache_in,
            qo_indptr,
            kv_indptr,
            kv_indices,
            scratch,
            epoch,
            layer,
            out_ptr,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch, scr_bytes


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("s", [7, 14])
def test_global_attn_parity(tp: int, s: int):
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    scale = 128**-0.5
    n_req, l_ext = GA.req_geom(s)
    h_q, h_kv = L.qh(tp), L.kvh(tp)
    pool = 4096
    fn, sb = _build_global_test(s, tp, scale)
    scr = torch.zeros(sb, dtype=torch.uint8, device=dev)
    epoch = torch.zeros(16, dtype=torch.int32, device=dev)
    kc = torch.randn(pool, h_kv, 128, dtype=torch.bfloat16, device=dev).to(
        torch.float8_e4m3fn
    )
    vc = torch.randn(pool, h_kv, 128, dtype=torch.bfloat16, device=dev).to(
        torch.float8_e4m3fn
    )
    q = torch.randn(s, h_q, 128, dtype=torch.bfloat16, device=dev)
    ke = torch.randn(s, h_kv, 128, dtype=torch.bfloat16, device=dev)
    ve = torch.randn(s, h_kv, 128, dtype=torch.bfloat16, device=dev)
    out = torch.empty_like(q)
    qo_indptr = torch.tensor(
        [i * l_ext for i in range(n_req + 1)], dtype=torch.int64, device=dev
    )
    for plen in (0, 17, 193, 2048):
        lens = [max(0, plen - 13 * i) for i in range(n_req)]
        kv_indptr = torch.tensor(
            [0] + [sum(lens[: i + 1]) for i in range(n_req)],
            dtype=torch.int32,
            device=dev,
        )
        kv_indices = torch.randperm(pool, device=dev)[: max(sum(lens), 1)].to(
            torch.int64
        )
        epoch[:1].add_(1)
        _run_compiled(
            fn,
            q.data_ptr(),
            ke.data_ptr(),
            ve.data_ptr(),
            kc.data_ptr(),
            vc.data_ptr(),
            qo_indptr.data_ptr(),
            kv_indptr.data_ptr(),
            kv_indices.data_ptr(),
            scr.data_ptr(),
            epoch.data_ptr(),
            1,
            out.data_ptr(),
            torch.cuda.current_stream(),
        )
        torch.cuda.synchronize()
        ref = _ref_global(q, ke, ve, kc, vc, qo_indptr, kv_indptr, kv_indices, scale)
        diff = (out.float() - ref.float()).abs().max().item()
        cos = F.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert diff < 0.02 and cos > 0.9999
