# SPDX-License-Identifier: Apache-2.0
"""GPU kernel parity tests for Ergo fused SWA-512 attention and draft_front."""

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
from sgl_amd_mono.ergo.gfx950 import draft_layer as DK
from sgl_amd_mono.ergo.gfx950 import layout as L
from sgl_amd_mono.ergo.gfx950.base import BLOCKS, THREADS
from sgl_amd_mono.ergo.gfx950.layer import (
    BUFFERS,
    MAILBOXES,
    scratch_bytes,
    scratch_layout,
    step_tag,
)
from sgl_amd_mono.ergo.gfx950.ops import CM_DEV, ld, st
from sgl_amd_mono.ergo.gfx950.stages import swa_attn as SWA


def _ref_swa(q, ke, ve, kc, vc, qo_indptr, kv_indptr, kv_indices, window=511):
    _, h_q, d = q.shape
    h_kv = ke.shape[1]
    gqa = h_q // h_kv
    out = torch.zeros_like(q)
    scale = d**-0.5
    for b in range(qo_indptr.numel() - 1):
        qs, qe = qo_indptr[b].item(), qo_indptr[b + 1].item()
        l_ext = qe - qs
        if l_ext == 0:
            continue
        rs, re = kv_indptr[b].item(), kv_indptr[b + 1].item()
        raw_len = re - rs
        skip = max(raw_len - window, 0)
        p_start = rs + skip
        p_len = raw_len - skip
        slots = kv_indices[p_start : p_start + p_len]
        k_all = torch.cat([kc[slots].float(), ke[qs:qe].float()], dim=0)
        v_all = torch.cat([vc[slots].float(), ve[qs:qe].float()], dim=0)
        q_pos = torch.arange(l_ext, device=q.device)[:, None] + p_len
        k_pos = torch.arange(p_len + l_ext, device=q.device)[None, :]
        vis = (k_pos <= q_pos) & (q_pos - k_pos <= window)
        for h in range(h_q):
            kvh = h // gqa
            scores = (q[qs:qe, h].float() @ k_all[:, kvh].T) * scale
            scores = scores.masked_fill(~vis, float("-inf"))
            out[qs:qe, h] = (torch.softmax(scores, dim=-1) @ v_all[:, kvh]).to(
                torch.bfloat16
            )
    return out


def _build_swa_test(s: int, tp: int):
    scr = scratch_layout(s, tp)

    @fx.struct
    class SwaLds:
        swa: fx.Array[fx.Int32, SWA.swa_lds_words(), 16]

    @flyc.kernel(name=f"test_swa_tp{tp}_s{s}", known_block_size=[THREADS, 1, 1])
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
        lds = fx.SharedAllocator().allocate(SwaLds).peek()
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
            "swa_lds": lds.swa.ptr,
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
        for region in MAILBOXES:
            c[region] = sreg(scratch, scr[region][0], region)
        for buf in BUFFERS:
            c[buf] = scratch + fx.Int64(scr[buf][0])
        SWA.run_swa_attn(c)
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

    return launch


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("s", [7, 9, 14])
def test_swa_attn_parity(tp: int, s: int):
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    n_req, l_ext = SWA.req_geom(s)
    h_q, h_kv = L.qh(tp), L.kvh(tp)
    pool = 2048
    fn = _build_swa_test(s, tp)
    scr = torch.zeros(
        scratch_bytes(scratch_layout(s, tp)), dtype=torch.uint8, device=dev
    )
    epoch = torch.zeros(16, dtype=torch.int32, device=dev)
    kc = torch.randn(pool, h_kv, 128, dtype=torch.bfloat16, device=dev)
    vc = torch.randn(pool, h_kv, 128, dtype=torch.bfloat16, device=dev)
    q = torch.randn(s, h_q, 128, dtype=torch.bfloat16, device=dev)
    ke = torch.randn(s, h_kv, 128, dtype=torch.bfloat16, device=dev)
    ve = torch.randn(s, h_kv, 128, dtype=torch.bfloat16, device=dev)
    out = torch.empty_like(q)
    qo_indptr = torch.tensor(
        [i * l_ext for i in range(n_req + 1)], dtype=torch.int64, device=dev
    )
    for plen in (0, 17, 511, 1024):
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
        ref = _ref_swa(q, ke, ve, kc, vc, qo_indptr, kv_indptr, kv_indices)
        diff = (out.float() - ref.float()).abs().max().item()
        cos = F.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert diff < 0.02 and cos > 0.9999


@pytest.mark.parametrize("s", [6, 12])
def test_draft_front_parity(s: int):
    dev = torch.device("cuda:0")
    torch.manual_seed(100 + s)
    tp = DK.DRAFT_TP
    key = DK.DraftBuild(tokens=s, tp=tp, eps=1e-12)
    scr = torch.zeros(
        DK.draft_scratch_bytes(DK.draft_scratch_layout(s, tp)),
        dtype=torch.uint8,
        device=dev,
    )
    epoch = torch.zeros(16, dtype=torch.int32, device=dev)
    x_in = torch.randn(s, DK.H, dtype=torch.bfloat16, device=dev) * 0.5
    in_w = torch.randn(DK.H, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    w_qkv = torch.randn(L.qkv_rows(tp), DK.H, dtype=torch.bfloat16, device=dev) * 0.05
    q_nw = torch.randn(DK.D, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    k_nw = torch.randn(DK.D, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    cos_sin = torch.randn(2048, DK.D, dtype=torch.float32, device=dev)
    positions = torch.arange(10, 10 + s, dtype=torch.int64, device=dev)
    out = torch.empty(s, DK.H, dtype=torch.bfloat16, device=dev)
    q_out = torch.empty(s, L.core(tp), dtype=torch.bfloat16, device=dev)
    k_out = torch.empty(s, L.kvh(tp) * DK.D, dtype=torch.bfloat16, device=dev)
    v_out = torch.empty(s, L.kvh(tp) * DK.D, dtype=torch.bfloat16, device=dev)

    epoch[:1].add_(1)
    DK.run_draft_front(
        key,
        dict(
            x_in=x_in,
            in_w=in_w,
            out=out,
            w_qkv=w_qkv,
            q_norm_w=q_nw,
            k_norm_w=k_nw,
            cos_sin=cos_sin,
            positions=positions,
            q_out=q_out,
            k_out=k_out,
            v_out=v_out,
        ),
        scratch=scr,
        epoch=epoch,
        layer=0,
    )
    torch.cuda.synchronize()

    def rms(x, w):
        xf = x.float()
        return (
            xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-12) * w.float()
        ).to(torch.bfloat16)

    def rope(x):
        cs = cos_sin[positions].to(torch.bfloat16).float()
        c, sn = cs[:, None, :64], cs[:, None, 64:]
        x0, x1 = x[..., :64].float(), x[..., 64:].float()
        y0 = (x0 * c).to(torch.bfloat16).float() - (x1 * sn).to(torch.bfloat16).float()
        y1 = (x1 * c).to(torch.bfloat16).float() + (x0 * sn).to(torch.bfloat16).float()
        return torch.cat([y0, y1], dim=-1).to(torch.bfloat16)

    qkv = (rms(x_in, in_w).float() @ w_qkv.float().T).to(torch.bfloat16)
    q_ref = rope(rms(qkv[:, :1024].view(s, 8, 128), q_nw)).view(s, 1024)
    k_ref = rope(rms(qkv[:, 1024:1152].view(s, 1, 128), k_nw)).view(s, 128)
    v_ref = qkv[:, 1152:]
    assert (
        F.cosine_similarity(q_out.float().flatten(), q_ref.float().flatten(), dim=0)
        > 0.9999
    )
    assert (
        F.cosine_similarity(k_out.float().flatten(), k_ref.float().flatten(), dim=0)
        > 0.9999
    )
    assert (
        F.cosine_similarity(v_out.float().flatten(), v_ref.float().flatten(), dim=0)
        > 0.9999
    )
