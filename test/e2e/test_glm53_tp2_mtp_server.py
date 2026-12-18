"""GLM-5.3 (MXFP4) with --enable-amd-monokernel and MTP on MI355X, TP2
(``glm53_tp2_mtp_server.py``: FP8 KV, Triton DSA), on both sides of the 12-row cap.

Target-verify steps of 1 to 3 MTP4 requests (4, 8 and 12 rows, at widths 4, 8 and
12) and of 1 or 2 MTP6 requests (6 and 12 rows, at widths 8 and 12, 2 pad rows at
6) run the kernels; one request more (16 and 18 rows) runs SGLang's forward. Both
ranks' startup lines name the widths and the routed steps; every captured graph
replays, the fallback's included, and the widest covered batch replays again after
it; the tokens of covered steps scored again by the normal prefill path (KL
consistency); and each covered layer against the normal one in verify steps at
every covered width. At TP2 a NextN draft extend wider than 4 rows runs SGLang's
forward."""

import re
import tempfile
import unittest
from pathlib import Path

import requests
import test_glm53_server as glm53_tests
from glm53_server import MTP, MTP6, TP2_ARGS
from glm53_tp2_mtp_server import ARGS, ARGS_MTP6, MODEL
from sglang.test.kl_test_utils import (
    test_input_output_logprobs_match_helper as assert_logprobs_match,
)
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    terminate_and_kill_process_tree,
)

# GLM-5.3's MXFP4 checkpoint (A4W4 dense layers too): GLM-5.2's keeps its dense MLPs
# bf16 and its TP2 launches width 4 only
A4W4 = glm53_tests.MXFP4 and not glm53_tests.NATIVE_FP4
PROMPTS = [
    "Explain why the sky appears blue.",
    "Explain how a rainbow forms.",
    "Explain why the ocean appears blue.",
    "Explain how snowflakes form.",
]
NEW_TOKENS = 64


class _Tp2Mtp:
    """A TP2 MTP server whose captured decode graphs run 1 request to one past the
    largest covered batch: up to ``COVERED`` requests of ``TOKENS`` verify rows run
    the launches built at ``WIDTHS``."""

    SERVER_ARGS: list
    TOKENS: int
    COVERED: int
    WIDTHS: list
    # SGLang's routed shapes are the device's (TP8 takes 16 rows): a fallback batch
    # whose rows are among them enters the spec's forward, which runs SGLang's
    WRAPPED: bool

    @classmethod
    def setUpClass(cls):
        cls.batches = list(range(1, cls.COVERED + 2))
        cls.logs = tuple(
            tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")
        )
        cls.process = glm53_tests._launch(
            args=cls.SERVER_ARGS,
            extra_env={"HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"},
            extra_args=[
                "--max-running-requests",
                str(len(cls.batches)),
                "--cuda-graph-max-bs-decode",
                str(len(cls.batches)),
                "--cuda-graph-bs-decode",
                *map(str, cls.batches),
                "--decode-log-interval",
                "1",
                "--disable-radix-cache",
                "--watchdog-timeout",
                "1200",
            ],
            log=cls.logs,
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)
        for log in getattr(cls, "logs", ()):
            log.close()

    def _log(self):
        return "".join(Path(f.name).read_text() for f in self.logs)

    def test_both_ranks_build_the_widths_and_route_the_steps(self):
        # routing is fixed at startup; without this the other tests could pass on
        # the normal path
        fallback = len(self.batches)
        routed = self.batches if self.WRAPPED else self.batches[:-1]
        route = (
            f"target_verify steps of batch size {routed} x {self.TOKENS} tokens "
            f"({len(routed)} of {fallback} captured decode graphs)"
        )
        lines = self._log().splitlines()
        for rank in range(2):
            ours = [line for line in lines if f" TP{rank} " in line]
            build = [line for line in ours if "TP2 builds the launches at" in line]
            self.assertEqual(len(build), 1, f"TP{rank}")
            self.assertIn(f"widths {self.WIDTHS}; steps of up to 12 rows", build[0])
            self.assertEqual(
                f"routed steps of [{fallback * self.TOKENS}] rows" in build[0],
                self.WRAPPED,
                build[0],
            )
            self.assertTrue(any(route in line for line in ours), f"TP{rank}: {route}")

    def test_every_graph_replays_past_the_cap_and_back(self):
        # each captured batch in turn, the fallback's included, then the widest
        # covered batch again on the same server
        for n in [*self.batches, self.COVERED]:
            replay = re.compile(rf"Decode batch, #running-req: {n}, .*cuda graph: True")
            before = len(replay.findall(self._log()))
            r = requests.post(
                DEFAULT_URL_FOR_TEST + "/generate",
                json={
                    "text": PROMPTS[:n],
                    "sampling_params": {
                        "max_new_tokens": NEW_TOKENS,
                        "ignore_eos": True,
                        "temperature": 0,
                    },
                },
                timeout=600,
            )
            r.raise_for_status()
            results = r.json()
            self.assertEqual(len(results), n)
            for out in results:
                self.assertEqual(out["meta_info"]["completion_tokens"], NEW_TOKENS)
                self.assertGreater(out["meta_info"]["spec_verify_ct"], 0)
            self.assertGreater(len(replay.findall(self._log())), before, n)

    def test_covered_steps_match_prefill(self):
        # one batch per covered request count: every verify step at a covered width
        for n in range(1, self.COVERED + 1):
            assert_logprobs_match(
                DEFAULT_URL_FOR_TEST,
                {MODEL: {"kl_div": glm53_tests.KL_BOUND}},
                MODEL,
                max_samples=n,
                max_new_tokens=512,
                trust_remote_code=True,
            )


@unittest.skipUnless(A4W4, "TP2 MTP past 4 rows needs GLM-5.3's A4W4 checkpoint")
class TestMonokernelMtp4Tp2(_Tp2Mtp, CustomTestCase):
    """MTP4: 4, 8 and 12 rows at widths 4, 8 and 12; 16 rows runs SGLang's
    forward from inside the spec's."""

    SERVER_ARGS, TOKENS, COVERED, WIDTHS, WRAPPED = ARGS, 4, 3, [4, 8, 12], True


@unittest.skipUnless(A4W4, "TP2 MTP past 4 rows needs GLM-5.3's A4W4 checkpoint")
class TestMonokernelMtp6Tp2(_Tp2Mtp, CustomTestCase):
    """MTP6: 6 and 12 rows at widths 8 and 12; 18 rows is no routed shape and
    runs SGLang's forward directly."""

    SERVER_ARGS, TOKENS, COVERED, WIDTHS, WRAPPED = ARGS_MTP6, 6, 2, [8, 12], False


@unittest.skipUnless(A4W4, "TP2 MTP past 4 rows needs GLM-5.3's A4W4 checkpoint")
class TestMonokernelCheckTp2Mtp(CustomTestCase):
    """Each covered layer against the normal one (SGLANG_AMD_MONO_CHECK, eager) in
    TP2 verify steps past 2048 keys, on the recipe's E4M3 MLA cache, and each MTP
    draft step on the NextN launches against SGLang's."""

    recipe = TP2_ARGS
    _check_layers = glm53_tests.TestMonokernelCheck._check_layers

    def test_each_covered_mtp4_verify_layer_within_its_numerics(self):
        # 1 to 3 requests: 4, 8 and 12 rows. The 1-request draft extend (4 rows)
        # runs the NextN indexer launch; those of 8 and 12 rows run SGLang's
        self._check_layers(
            MTP,
            ((1, 200), (2, 200), (3, 200)),
            new_tokens=16,
            rows=(4, 8, 12),
            every_draft_extend=False,
        )

    def test_each_covered_mtp6_verify_layer_within_its_numerics(self):
        # 1 or 2 requests: 6 rows (at width 8) and 12. No draft extend (6 or 12
        # rows) has a TP2 launch
        self._check_layers(
            MTP6,
            ((1, 200), (2, 200)),
            new_tokens=16,
            rows=(6, 12),
            draft_extend=False,
            every_draft_extend=False,
        )


if __name__ == "__main__":
    unittest.main()
