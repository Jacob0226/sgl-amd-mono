"""The GLM-5.3 gfx950 layer launch on random weights in SGLang's layouts (RFC
#43949), under torchrun at TP2, TP4 and TP8 (``glm53/check_layer.py``), at every width
the spec builds at that TP size: each launch kind finishes on every rank with no error
word and the same output, on the bf16 and the E4M3 MLA cache, and writes exactly its
live rows' cache rows (none of a pad row's); a step of 2 to 4 requests' verify rows
equals a 4-row launch of each request (FP8 and MXFP4 MLPs, and MXFP4 experts on
MXFP8 rows up to the rows they are served at); a graph of the model
order's first launches, and of layer 0, the dense layers, the first MoE layers and
the tail, replays the eager step bitwise, for one request a row and for verify rows;
every selected token of a row past 2048 keys is a pair tagged with its indexer
launch's tag that holds the slot the launch publishes; a dense layer's MLP and the tail's
logits are within the spec's bounds against f32 references, and fail them with a
scale or the final norm off; layer 0 from the token ids equals the dense launch fed
the gathered embedding rows; every indexer row's list is the exact top-k of the
launch's scores in the selection's order (``glm53/check_topk.py``), on random, tied,
zero and recency-heavy index caches, at about 8K and 300K keys (and for layer 0 and
a dense layer at 8K and 128K); and each NextN (MTP draft) launch equals the plain
launch of its kind fed its own entry rows, bitwise, with its entry within its
bounds, its step tables equal to the torch ops, and a draft step's graph replaying
bitwise (``glm53/check_nextn.py``). With MXFP4 MLPs: each
launch kind's MLP against the AITER ops SGLang runs (``glm53/check_mxfp4.py``), the
cache writes, the graph replays and the NextN launches as above. At TP2 with A4W4
weights, the MTP verify launches of widths 8 and 12 (MTP4 chains, and MTP6 chains
with pad rows): the dense layers, the shared and indexer layers and the tail write
only their live rows' caches, tag their selections and replay the eager step; the
experts, routed slots repeated across rows included, within the AITER ops; and each
row's exact top-k at about 8K and 100K keys on random and tied caches."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

from sgl_amd_mono.glm53 import spec as glm53


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


CHECK = Path(__file__).with_name("glm53") / "check_layer.py"
TOPK = Path(__file__).with_name("glm53") / "check_topk.py"
NEXTN = Path(__file__).with_name("glm53") / "check_nextn.py"
MXFP4 = Path(__file__).with_name("glm53") / "check_mxfp4.py"
# the widths the spec builds at each TP size for decode and MTP4 (TP2's MTP widths 8
# and 12 on A4W4 weights: TestMonoGlm53Tp2WideKernels)
WIDTHS = {2: "4", 4: "2,4,8,12", 8: "2,4,8,12,16"}
# The PR test (MONO_CI_QUICK_KERNELS=1) checks every TP size at its first and last
# width (2 and 12 at TP4, 2 and 16 at TP8: each side of the paired launch, S >= 4);
# the nightly checks every width.


def _widths() -> dict:
    if os.environ.get("MONO_CI_QUICK_KERNELS"):
        return {
            tp: ",".join(dict.fromkeys((rows.split(",")[0], rows.split(",")[-1])))
            for tp, rows in WIDTHS.items()
        }
    return WIDTHS


@unittest.skipIf(_gfx950_gpus() < 8, "needs 8 gfx950 GPUs")
class TestMonoGlm53Kernels(CustomTestCase):
    def _check(self, *args: str, script: Path = CHECK, max_rows=None) -> None:
        """``max_rows``: the rows a TP size's launches take at most (default 16)."""
        for tp, widths in _widths().items():
            cap = (max_rows or {}).get(tp, 16)
            rows = ",".join(w for w in widths.split(",") if int(w) <= cap)
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc-per-node={tp}",
                f"--master-port={29630 + tp}",
                str(script),
                "--rows",
                rows,
                *args,
            ]
            result = subprocess.run(cmd, timeout=3600)
            self.assertEqual(result.returncode, 0, f"{' '.join(args)} at TP{tp}")

    def test_each_launch_kind_writes_its_rows(self):
        # the last row a pad row
        for kind in ("shared", "index", "dense", "embed"):
            for kv in ("bf16", "fp8"):
                self._check("--kind", kind, "--kv", kv, "--rowsets", "p1", "--writes")

    def test_graph_replays_equal_the_eager_step(self):
        # 3 shared launches, an indexer launch, 3 shared, an indexer launch
        self._check(
            "--kind",
            "model",
            "--launches",
            "8",
            "--replays",
            "20",
            "--rowsets",
            "p0,v4",
        )

    def test_graph_replays_with_the_dense_layers_and_the_tail(self):
        # layer 0 from the tokens, 2 dense launches, 3 shared, an indexer launch and
        # the tail
        self._check(
            "--kind", "full", "--launches", "7", "--replays", "20", "--rowsets", "p1,v4"
        )

    def test_a_wide_step_s_rows_equal_4_row_launches_on_them(self):
        # each run of 4 rows of a wider step against a 4-row launch on them, bitwise:
        # one request a row (decode, the CI recipe's step) and 4 verify rows a
        # request, on the bf16 and the E4M3 MLA cache, and on FP8 and MXFP4 MLPs; and
        # GLM-5.2's MXFP4 experts on MXFP8 rows, whose wide steps' down (DEDUP)
        # against the 4-row launch's per-row one, up to the rows they are served at
        for kv, mlp, cap in (
            ("bf16", (), None),
            ("fp8", (), None),
            ("fp8", ("--mxfp4",), None),
            ("fp8", ("--mxfp4", "--native-fp4"), glm53.NATIVE_FP4_ROWS),
        ):
            self._check(
                "--kind",
                "model",
                "--launches",
                "4",
                "--rowsets",
                "p0,v4",
                "--kv",
                kv,
                "--split-check",
                "4",
                *mlp,
                max_rows=cap,
            )

    def test_dense_mlp_within_its_bounds(self):
        for kv in ("bf16", "fp8"):
            self._check(
                "--kind", "dense", "--kv", kv, "--rowsets", "p0,p1", "--check-dense"
            )

    def test_layer_0_from_the_tokens_equals_the_dense_launch(self):
        self._check(
            "--kind", "embed", "--launches", "1", "--rowsets", "p0,p1", "--check-embed"
        )

    def test_tail_logits_within_their_bounds(self):
        self._check("--kind", "head", "--launches", "0", "--check-head")

    def test_selected_tokens_carry_the_launch_tag(self):
        self._check("--kind", "index", "--check-tags", "--rowsets", "p0,v4")

    def test_the_nextn_launches_equal_the_plain_ones_on_their_entry(self):
        for kv in ("bf16", "fp8"):
            self._check("--kv", kv, script=NEXTN)

    def test_indexer_selects_the_exact_top_k(self):
        self._check("--pos", "8447,300000", script=TOPK)
        # layer 0 from the tokens and a dense layer: the same indexer stages
        self._check("--kind", "embed", "--pos", "8447,131071", script=TOPK)

    def test_mxfp4_mlps_within_the_aiter_ops(self):
        for kind in ("shared", "index", "dense"):
            self._check("--kind", kind, script=MXFP4)

    def test_mxfp4_launches_write_their_rows_and_replay(self):
        for kind in ("shared", "index", "dense", "embed"):
            self._check("--kind", kind, "--rowsets", "p1", "--writes", "--mxfp4")

    def test_mxfp8_rows_launches_write_their_rows_and_replay(self):
        # GLM-5.2's Quark checkpoint: MXFP4 experts on MXFP8 rows (the FP4 MFMA), as
        # served (up to spec.NATIVE_FP4_ROWS); the dense layers and the NextN layer
        # keep FP8 experts
        def check(*args):
            self._check(
                *args, "--mxfp4", "--native-fp4", max_rows=glm53.NATIVE_FP4_ROWS
            )

        for kind in ("shared", "index"):
            for kv in ("bf16", "fp8"):
                check("--kind", kind, "--kv", kv, "--rowsets", "p1", "--writes")
        check(
            "--kind",
            "model",
            "--launches",
            "8",
            "--replays",
            "20",
            "--rowsets",
            "p0,v4",
        )
        check(
            "--kind", "full", "--launches", "7", "--replays", "20", "--rowsets", "p1,v4"
        )
        check("--kind", "index", "--check-tags", "--rowsets", "p0,v4")

    def test_mxfp4_nextn_launches_equal_the_plain_ones_on_their_entry(self):
        self._check("--mxfp4", script=NEXTN)


@unittest.skipIf(_gfx950_gpus() < 2, "needs 2 gfx950 GPUs")
class TestMonoGlm53Tp2WideKernels(CustomTestCase):
    def _check(self, script, width, rowset, *args):
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node=2",
            "--master-port=29632",
            str(script),
            "--rows",
            str(width),
            "--rowsets",
            rowset,
            "--kv",
            "fp8",
            *args,
        ]
        result = subprocess.run(
            cmd,
            env={**os.environ, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"},
            timeout=3600,
        )
        self.assertEqual(
            result.returncode, 0, f"{script.name} w{width} {rowset} {' '.join(args)}"
        )

    def test_wide_verify_chains_write_only_live_rows_and_replay(self):
        for width, rowset in ((8, "v4,v6p2"), (12, "v4,v6,v6p6")):
            with self.subTest(width=width, rowset=rowset):
                self._check(
                    CHECK,
                    width,
                    rowset,
                    "--kind",
                    "full",
                    "--launches",
                    "7",
                    "--mxfp4",
                    "--writes",
                    "--check-tags",
                    "--replays",
                    "5",
                )

    def test_the_wide_moe_matches_aiter(self):
        for width, rowset in ((8, "v6p2"), (12, "v6")):
            with self.subTest(width=width):
                self._check(MXFP4, width, rowset, "--kind", "index")

    def test_packed_slots_with_repeated_experts_match_aiter(self):
        for width, rowset in ((8, "v4,v6p2"), (12, "v6")):
            with self.subTest(width=width, rowset=rowset):
                self._check(
                    MXFP4, width, rowset, "--kind", "shared", "--similar", "0.05"
                )

    def test_exact_topk_for_wide_verify_chains(self):
        for width, rowset in ((8, "v4,v6p2"), (12, "v4,v6")):
            with self.subTest(width=width, rowset=rowset):
                self._check(
                    TOPK,
                    width,
                    rowset,
                    "--pos",
                    "8447,100351",
                    "--caches",
                    "random,ties",
                    "--mxfp4",
                )


if __name__ == "__main__":
    unittest.main()
