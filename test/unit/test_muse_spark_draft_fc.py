"""The Muse Spark draft's D-FC launch (``DraftRunner.launch_fc``) on CPU: one FlyDSL
compile a row bucket, whose call also launches, then positional calls of the
compiled function. An ordinary call of the ``@flyc.jit`` launch traces the kernel
again on every call on FlyDSL >= 0.5, and D-FC runs eagerly every decode step."""

import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

from sgl_amd_mono.muse_spark import draft as muse_draft
from sgl_amd_mono.muse_spark import gfx950

BUCKETS = (8, 16, 32)
H = 4


class _Launch:
    """A ``@flyc.jit`` launch: calling it directly is the per-call trace."""

    def __init__(self, bucket):
        self.bucket = bucket

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"bucket {self.bucket}: the launch was called directly")


class _Compiled:
    """``flyc.compile``'s CompiledFunction: records its positional calls."""

    def __init__(self, launch, args):
        self.launch = launch
        self.calls = [args]  # the compile call launches too

    def __call__(self, *args, **kwargs):
        assert not kwargs, kwargs
        self.calls.append(args)


def _runner():
    r = object.__new__(muse_draft.DraftRunner)
    r.rank = 3
    r.fc_scratch = torch.zeros(8, dtype=torch.uint8)
    r.fc_peers = SimpleNamespace(
        local=1234, addresses=torch.zeros(8, dtype=torch.int64)
    )
    r.fc_epoch = torch.zeros(8, dtype=torch.int32)
    r._fc_cs = {}
    r.built = []

    def fc_kernel(bucket):
        r.built.append(bucket)
        return _Launch(bucket)

    r.fc_kernel = fc_kernel
    return r


def test_d_fc_compiles_once_a_bucket_and_then_calls_the_compiled_function():
    dfc = ModuleType("sgl_amd_mono.muse_spark.gfx950.draft_fc")
    dfc.H = H
    dfc.fc_bucket = lambda rows: next(b for b in BUCKETS if rows <= b)
    compiles = []

    def compile_(launch, *args, **kwargs):
        assert not kwargs, kwargs
        compiles.append(_Compiled(launch, args))
        return compiles[-1]

    runner = ModuleType("sgl_amd_mono.muse_spark.gfx950.runner")
    runner._ptr = lambda t: t.data_ptr()
    flyc = ModuleType("flydsl.compiler")
    flyc.compile = compile_
    flydsl = ModuleType("flydsl")
    flydsl.compiler = flyc
    stream = object()
    r = _runner()
    rows_seq = [1, 8, 3, 9, 16, 32, 20, 5, 32]
    with (
        mock.patch.dict(
            sys.modules,
            {
                dfc.__name__: dfc,
                runner.__name__: runner,
                "flydsl": flydsl,
                "flydsl.compiler": flyc,
            },
        ),
        mock.patch.object(gfx950, "draft_fc", dfc, create=True),
        mock.patch.object(gfx950, "runner", runner, create=True),
    ):
        for rows in rows_seq:
            x = torch.zeros(rows, 16, dtype=torch.bfloat16)
            ws = torch.zeros(16, dtype=torch.bfloat16)
            w_norm = torch.zeros(16, dtype=torch.bfloat16)
            out = r.launch_fc(x, ws, w_norm, stream)
            assert out.shape == (rows, H) and out.dtype == torch.bfloat16

    assert r.built == [8, 16, 32]
    assert [c.launch.bucket for c in compiles] == [8, 16, 32]
    assert r._fc_cs == {8: compiles[0], 16: compiles[1], 32: compiles[2]}
    calls = [c for comp in compiles for c in comp.calls]
    assert len(calls) == len(rows_seq)  # one launch a call, the compiling ones included
    for comp in compiles:
        for args in comp.calls:
            assert len(args) == 11
            rows, rank, epoch, last = args[7], args[8], args[9], args[10]
            assert dfc.fc_bucket(rows) == comp.launch.bucket
            assert rank == 3 and epoch == r.fc_epoch.data_ptr() and last is stream
            assert args[5] == 1234 and args[6] == r.fc_peers.addresses.data_ptr()
    assert [c[7] for c in compiles[0].calls] == [1, 8, 3, 5]
    assert [c[7] for c in compiles[1].calls] == [9, 16]
    assert [c[7] for c in compiles[2].calls] == [32, 20, 32]
