# SPDX-License-Identifier: Apache-2.0
"""Exercise both EP partitions, the served graph widths and the peer stop."""

import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

WORKER = Path(__file__).with_name("ergo") / "check_layer.py"


def count():
    if not (torch.version.hip and torch.cuda.is_available()):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


@unittest.skipIf(count() < 4, "needs at least four gfx950 GPUs")
class TestErgoKernels(CustomTestCase):
    def test_numerics_and_replay(self):
        widths = (
            ["7", "14"]
            if os.environ.get("MONO_CI_QUICK_KERNELS") == "1"
            else ["7", "9", "14"]
        )
        for tp in (4, 8):
            if tp > count():
                continue
            for args in (["--rope", "--kv", "1"], ["--kv", "2"]):
                with self.subTest(tp=tp, args=args):
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "torch.distributed.run",
                            "--standalone",
                            "--nproc-per-node",
                            str(tp),
                            str(WORKER),
                            "--front",
                            "--steps",
                            "2",
                            "--replays",
                            "24",
                            "--widths",
                            *widths,
                            *args,
                        ],
                        check=True,
                        timeout=1000,
                        env={**os.environ, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"},
                    )

    def test_one_stalled_rank_stops_all_four(self):
        # torchrun kills siblings of a failed worker, which would hide a hung peer.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        with tempfile.TemporaryDirectory() as tmp:
            procs = {}
            stopped = {}
            try:
                for rank in range(4):
                    env = {
                        **os.environ,
                        "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
                        "SGLANG_AMD_MONO_FAULT_INJECT": "1:1:3",
                        "DEADLINE_S": "5",
                        "WORLD_SIZE": "4",
                        "LOCAL_RANK": str(rank),
                        "RANK": str(rank),
                        "MASTER_ADDR": "127.0.0.1",
                        "MASTER_PORT": port,
                    }
                    with open(Path(tmp) / str(rank), "w") as log:
                        procs[rank] = subprocess.Popen(
                            [
                                sys.executable,
                                str(WORKER),
                                "--front",
                                "--widths",
                                "7",
                                "--guard",
                                "--steps",
                                "6",
                            ],
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                deadline = time.monotonic() + 420
                while time.monotonic() < deadline and len(stopped) < len(procs):
                    for rank, proc in procs.items():
                        if proc.poll() is not None:
                            stopped.setdefault(rank, time.monotonic())
                    time.sleep(0.1)
                self.assertEqual(
                    set(stopped), set(procs), "a peer hung after the injected stall"
                )
                for rank, proc in procs.items():
                    data = (Path(tmp) / str(rank)).read_text()
                    self.assertIn(f"rank {rank} completed 2", data, data[-1500:])
                    self.assertNotIn(f"rank {rank} completed 3", data)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertLess(stopped[rank] - stopped[1], 20)
            finally:
                for proc in procs.values():
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=30)
