# SPDX-License-Identifier: Apache-2.0
"""Real DSpark acceptance, verify-vs-prefill probabilities and crossing the route limit.

The CI accuracy job pairs all GSM8K questions with the same server without the flag.
"""

import os
import tempfile
from pathlib import Path

import requests
from ergo_server import ARGS, ENV, MODEL
from sglang.test.kl_test_utils import compare_kl_divergence
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST as URL
from sglang.test.test_utils import (
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

QUESTIONS = (
    "Explain how a stable priority queue handles deletion. Implement it in Python with tests and complexity bounds.",
    "Write a guide to the water cycle for a class of ten year olds, including an experiment with a glass jar.",
    "Prove that a directed acyclic graph has a topological order and implement the algorithm in Python.",
)


def _generate(ids, count):
    requests.post(
        URL + "/flush_cache", params={"timeout": 30}, timeout=40
    ).raise_for_status()
    response = requests.post(
        URL + "/generate",
        json={
            "input_ids": ids,
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": -1 if count else 0,
            "sampling_params": {
                "temperature": 0.0,
                "ignore_eos": True,
                "max_new_tokens": count,
            },
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json()


class TestErgoServer(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        env = {**os.environ, **ENV}
        if env.get("SGLANG_SIMULATE_ACC_LEN"):
            raise RuntimeError("This test needs real DSpark acceptance")
        cls.logs = (tempfile.NamedTemporaryFile(), tempfile.NamedTemporaryFile())
        cls.process = popen_launch_server(
            MODEL,
            URL,
            timeout=3600,
            other_args=ARGS + ["--enable-amd-monokernel"],
            env=env,
            return_stdout_stderr=cls.logs,
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)
        for log in getattr(cls, "logs", ()):
            log.close()

    def test_route_and_logprobs(self):
        log = "".join(Path(f.name).read_text(errors="replace") for f in self.logs)
        self.assertIn(
            "monokernel ergo_hip on gfx950 runs target_verify steps of batch size [1, 2] x 7 tokens",
            log,
        )
        prompts = []
        for text in QUESTIONS:
            response = requests.post(
                URL + "/tokenize",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": text}],
                    "chat_template_kwargs": {"thinking": False},
                },
                timeout=60,
            )
            response.raise_for_status()
            prompts.append(response.json()["tokens"])
        for bs in (1, 2, 3, 1):
            ids = prompts[:bs]
            decoded = _generate(ids, 256)
            self.assertEqual(len(decoded), bs)
            replay = _generate([p + r["output_ids"] for p, r in zip(ids, decoded)], 0)
            self.assertEqual(len(replay), bs)
            inputs, outputs = [], []
            for r, t in zip(decoded, replay):
                mi = r["meta_info"]
                self.assertGreater(mi["spec_verify_ct"], 0)
                self.assertGreater(mi["spec_accept_length"], 1.0)
                q = mi["output_token_logprobs"]
                z = t["meta_info"]["input_token_logprobs"][-len(q) :]
                self.assertEqual(len(q), 256)
                self.assertEqual([x[1] for x in z], r["output_ids"])
                self.assertEqual([x[1] for x in q], r["output_ids"])
                inputs.append([x[0] for x in z])
                outputs.append([x[0] for x in q])
            compare_kl_divergence(
                inputs, outputs, {MODEL: {"kl_div": 0.03}}, MODEL, f"batch {bs}"
            )
