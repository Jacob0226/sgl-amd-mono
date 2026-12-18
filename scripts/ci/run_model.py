"""One job of the AMD PR test, nightly or weekly run: one model's checks, inside
the SGLang ROCm container on a whole CI node.

    python3 scripts/ci/run_model.py --mode pr --model deepseek_v41 \\
        --checks server-startup,server-tests,kernel-tests,kernel-speed \\
        --pr /ci/pr --base /ci/base --out /ci/out --cache /cache

``--checks`` lists the job's checks (``models.CHECKS``; scope.py or
``models.py nightly|weekly`` writes the list, scripts/ci/README.md has the table).
They run in the order of ``models.CHECKS``, each the method of its name here. The
PR test stops at its first failed check (the ones after it are not run); the
nightly and weekly run them all. ``result.json`` (rewritten after each check) has
``checks``: {check: {state, detail, seconds}}, which report.py prints, and
``logs/`` each check's logs under its name. The job first prints what it runs on
(Env: the image, SGLang, sgl-amd-mono, AITER, FlyDSL, torch, ROCm ...) and keeps
it in ``result.json`` (``versions``), so a red run can be compared with a green one.

Each checkout is installed in turn over the image's sgl-amd-mono (editable), and
every server takes the PR's recipe (``test/e2e``), so the sides of a comparison
differ only in the package or in ``--enable-amd-monokernel``. Sides:

* ``base``: the PR's merge-base with its base branch, monokernels on (PR mode):
  kernel-speed and server-speed;
* ``on``: the PR (main in the nightly and weekly), monokernels on: server-speed
  and server-accuracy;
* ``off``: the same build, monokernels off (SGLang's own path): server-accuracy,
  and server-speed in the weekly run. It does not depend on the package, so the
  weekly run's result for the recipe is kept as the monokernel-off reference
  (``monokernel_off_ref``) and reused until the next weekly run.

A model whose ``models.py`` entry merged before its package has no base package;
its off side is its server-speed base. (A model new in the PR is not run at all:
``models.py`` comes from the base branch.) Kernel tests run with
MONO_CI_QUICK_KERNELS=1, at the widths each test picks as representative, except
in the weekly run, which sweeps every width.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shlex
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (  # noqa: E402
    CHECKS,
    COMMON_KERNEL_TESTS,
    GPU,
    ISL,
    MODELS,
    OSL,
    PROMPTS_PER_SLOT,
    RANGE_RATIO,
    eval_args,
    evals_for,
)
from report import (  # noqa: E402
    FAIL,
    NOT_RUN,
    PASS,
    SKIP,
    WARN,
    accuracy_result,
    speed_result,
    tests_result,
)

PORT = 31000
LAUNCH_TIMEOUT = 3600
SGL_EVAL = "sgl-eval==0.1.3"
# Trial runs of the CI itself: fewer examples a benchmark, other concurrencies.
NUM_EXAMPLES = os.environ.get("MONO_CI_NUM_EXAMPLES")
# The sgl-amd-mono SGLang's ROCm image installs (docker/rocm.Dockerfile names
# the commit).
IMAGE_BAKED_MONO_SRC = "/sgl-workspace/sgl-amd-mono"
# The requests server-startup sends.
STARTUP_REQUESTS = 8
CONCURRENCY = os.environ.get("MONO_CI_CONCURRENCY")


def per_question(run_dir):
    """{question id: fraction of its repeats answered right}, from sgl-eval's
    per-sample dumps (output-rs<repeat>.jsonl), for the paired GSM8K test."""
    right, seen = {}, {}
    for f in run_dir.glob("output-rs*.jsonl"):
        for line in f.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ok = row.get("symbolic_correct", row.get("is_correct"))
            if ok is None:
                continue
            q = str(row["id"])
            right[q] = right.get(q, 0) + bool(ok)
            seen[q] = seen.get(q, 0) + 1
    return {q: right[q] / seen[q] for q in seen}


def failure_signature(el, src):
    """How a test failed, from its junit ``<failure>``/``<error>`` element: its
    message (the exception and its text), with what changes between two runs of
    the same failure masked: the checkout's path, pytest's tmp dirs, object
    addresses. Two runs fail a test the same way when these match; a PR that makes
    a failing test fail differently (another hash, file, value) changes it."""
    msg = el.get("message") or el.tag
    msg = msg.replace(str(src), "<checkout>")
    msg = re.sub(r"/tmp/pytest-of-[^/\s]+/pytest-\d+", "<tmp>", msg)
    msg = re.sub(r"\b0x[0-9a-fA-F]+\b", "0x?", msg)
    return " ".join(msg.split())[:1000]


CUT_TENSOR = "tensor(?"


def same_failure(a, b):
    """Whether two signatures are the same failure, a tensor's values aside."""
    if a is None or b is None:
        return False
    a, b = _mask_tensors(a), _mask_tensors(b)
    if a == b:
        return True
    # a signature is cut at 1000 characters, inside a tensor whose values print
    # longer in one run than in the other
    return any(
        x.endswith(CUT_TENSOR)
        and len(x) > len(CUT_TENSOR)
        and y.startswith(x[: -len(CUT_TENSOR)])
        for x, y in ((a, b), (b, a))
    )


def _mask_tensors(msg):
    # A tensor's repr in an assertion message can show torch.empty or random
    # values, which differ between two runs of the same failure.
    out, i = [], 0
    while (j := msg.find("tensor(", i)) >= 0:
        depth, k = 0, j + len("tensor")
        while k < len(msg):
            depth += {"(": 1, ")": -1}.get(msg[k], 0)
            if depth == 0:
                break
            k += 1
        if k == len(msg):  # cut inside the tensor
            return "".join(out) + msg[i:j] + CUT_TENSOR
        out.append(msg[i:j] + "tensor(?)")
        i = k + 1
    return "".join(out) + msg[i:]


def versions(pr, base, mode):
    """What the job runs on, so a red run can be compared with a green one:
    {name: "short-sha date subject" of a git checkout, or the installed version}.
    "?" for what cannot be read: this never fails the job."""

    def commit(path):
        try:
            got = subprocess.run(
                ["git", "-C", str(path), "log", "-1", "--format=%h %cs %s"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return got.stdout.strip()[:120]

    def installed(*names):
        for name in names:
            try:
                return importlib.metadata.version(name)
            except Exception:  # not installed, or its metadata does not read
                continue
        return ""

    def package(names, checkout):
        """An installed package, with the commit of its checkout in the image."""
        version, at = installed(*names), commit(checkout)
        return f"{version} ({at})" if version and at else version or at

    def first_line(path):
        try:
            return Path(path).read_text().split("\n")[0].strip()
        except (OSError, ValueError):
            return ""

    table = [
        ("SGLang image", os.environ.get("CI_IMAGE", "")),
        ("node", platform.node()),
        ("SGLang", commit("/sgl-workspace/sglang")),
        ("sgl-amd-mono", commit(pr)),
        # a PR's merge-base
        *([("sgl-amd-mono base", commit(base))] if mode == "pr" else []),
        ("sgl-amd-mono baked into the image", commit(IMAGE_BAKED_MONO_SRC)),
        ("AITER", package(("amd-aiter", "aiter"), "/sgl-workspace/aiter")),
        ("FlyDSL", package(("flydsl",), "/sgl-workspace/FlyDSL")),
        ("torch", installed("torch")),
        ("triton", installed("triton", "pytorch-triton-rocm")),
        ("transformers", installed("transformers")),
        ("Python", platform.python_version()),
        (
            "ROCm",
            first_line("/opt/rocm/.info/version") or installed("rocm-sdk-core", "rocm"),
        ),
    ]
    # the kernel driver, where the container shows it
    driver = first_line("/sys/module/amdgpu/version")
    return {k: v or "?" for k, v in table} | (
        {"amdgpu driver": driver} if driver else {}
    )


FRAME = re.compile(r'File "([^"]+)", line (\d+)')  # a Python traceback's
PYTEST_FRAME = re.compile(r"^(\S+\.py):(\d+): ")  # pytest's, after each frame


def failure_reason(el, src=""):
    """Why a test failed, from its junit ``<failure>``/``<error>`` element: (the
    error, in one line; ``file:line`` of the deepest frame inside the checkout
    ``src``, or ""). The error is the root cause, not what wraps it: the
    traceback's first ``E`` block is the innermost exception; a Python traceback
    quoted inside it (a subprocess's) has the cause as its first exception; a
    unittest assertion ends with the test's own message after " : "."""
    src = str(src).rstrip("/")

    def inside(path):
        if src and path.startswith(src + "/"):
            return path[len(src) + 1 :]
        return "" if path.startswith(("/", "..")) or ":\\" in path else path

    block, frames, done = [], [], False
    for line in (el.text or "").splitlines():
        if line.startswith("E ") and not done:
            block.append(line[1:])
        elif m := PYTEST_FRAME.match(line):
            if path := inside(m[1]):
                frames.append(f"{path}:{m[2]}")
            if block:  # the frame that raised the first exception
                break
        elif block:
            done = True
    block = [x for x in block if x.strip()]
    at = frames[-1] if frames else ""
    if not block:
        return " ".join((el.get("message") or el.tag).split())[:300], at
    quoted = [i for i, x in enumerate(block) if x.strip().startswith("Traceback (")]
    if quoted:
        first = quoted[0]
        indent = len(block[first]) - len(block[first].lstrip())
        for n, x in enumerate(block[first + 1 :], first + 1):
            if len(x) - len(x.lstrip()) <= indent:  # the exception, after its frames
                its = [
                    f"{path}:{m[2]}"
                    for y in block[first:n]
                    if (m := FRAME.search(y)) and (path := inside(m[1]))
                ]
                return x.strip()[:300], its[-1] if its else at
    lines = [x.strip() for x in block]
    if lines[0].startswith("AssertionError") and " : " in lines[-1]:
        return lines[-1].rsplit(" : ", 1)[1][:300], at
    return lines[0][:300], at


def image_baked_head(versions):
    """The first lines of an image-baked check's result: the image, and the
    sgl-amd-mono commit in it ("sha date title" in ``versions``)."""
    read = str(versions.get("sgl-amd-mono baked into the image") or "")
    sha, date = [*read.split(), "?", "?"][:2]
    return (
        f"Image `{versions.get('SGLang image', '?')}`<br>"
        f"sgl-amd-mono in it: `{sha}` ({date})<br><br>"
    )


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.logs = self.out / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.key = args.model
        self.m = MODELS.get(args.model, {})
        # in the order of models.CHECKS, whatever the order they were given in
        self.checks = [c for c in CHECKS if c in args.checks.split(",")]
        self.result = {
            "model": args.model,
            "mode": args.mode,
            "checks": {
                c: {"state": NOT_RUN, "detail": "the job ended before it"}
                for c in self.checks
            },
            "name": self.m.get("name", "common"),
            "image": os.environ.get("CI_IMAGE", ""),
            "node": os.uname().nodename,
            "pr_sha": os.environ.get("CI_PR_SHA", ""),
            "base_sha": os.environ.get("CI_BASE_SHA", ""),
            "tests": {},
            "kernel_speed": {},
            "perf": {},
            "accuracy": {},
            "routing": {},
        }
        self.installed = None  # the checkout install() last installed
        self.install_failed = {}  # checkout -> why its install failed
        for k, v in self.m.get("paths", {}).items():
            os.environ[k] = v

    # -- plumbing -------------------------------------------------------------

    def save(self):
        # write then rename: the job's end may pack out/ while a check is saving
        tmp = self.out / "result.json.tmp"
        tmp.write_text(json.dumps(self.result, indent=2))
        os.replace(tmp, self.out / "result.json")

    def log(self, msg):
        print(f"[mono-ci {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def sh(self, cmd, name, cwd=None, env=None, timeout=None, echo=True):
        """Run ``cmd`` (a string, through bash) with its output in logs/<name>.log,
        and echoed when ``echo``. Returns the exit code; 124 on timeout."""
        path = self.logs / f"{name}.log"
        self.log(f"$ {cmd}  (cwd={cwd or os.getcwd()}, log={path.name})")
        argv = ["bash", "-c", cmd]
        if timeout:
            argv = ["timeout", "--kill-after=60", str(timeout), *argv]
        with open(path, "a") as f:
            p = subprocess.Popen(
                argv,
                cwd=cwd,
                env={**os.environ, **(env or {})},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,
            )
            for line in p.stdout:
                f.write(line)
                if echo:
                    sys.stdout.write(line)
            rc = p.wait()
        try:  # what the step left running (torchrun ranks, servers)
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.log(f"exit {rc}{' (timed out)' if rc == 124 else ''}: {name}")
        return rc

    def install(self, src):
        """Make ``src`` the installed sgl-amd-mono, with its own kernel cache. A
        no-op when ``src`` is already installed."""
        side = Path(src).name
        os.environ["SGLANG_AMD_MONO_CACHE_DIR"] = f"/tmp/sgl-amd-mono-cache-{side}"
        if self.installed == str(src):
            return
        if str(src) in self.install_failed:  # the same pip run would fail again
            raise RuntimeError(self.install_failed[str(src)])
        self.installed = None
        rc = self.sh(
            "pip uninstall -y -q sgl-amd-mono; "
            f"pip install -q --no-deps --no-build-isolation -e {shlex.quote(str(src))}",
            f"install-{side}",
        )
        if rc:
            self.install_failed[str(src)] = f"installing {src} failed"
            raise RuntimeError(self.install_failed[str(src)])
        self.installed = str(src)

    # -- tests ----------------------------------------------------------------

    def pytest(
        self,
        name,
        files,
        timeout,
        first_failure=False,
        src=None,
    ):
        """Run ``files`` of the PR's checkout (or of ``src``), stopping at the first
        failure if ``first_failure`` (pytest -x), and record the counts, which tests
        ran and which failed, as ``result["tests"][name]``. ``name`` is the
        check's, and the log's."""
        src = str(src or self.args.pr)
        files = [f for f in files if (Path(src) / f).exists()]
        if not files:
            return
        xml = self.logs / f"{name}.xml"
        x = "-x " if first_failure else ""
        rc = self.sh(
            f"python3 -m pytest -v -rA --continue-on-collection-errors --junitxml={xml} {x}"
            + " ".join(files),
            name,
            cwd=src,
            timeout=timeout,
        )
        counts = {"passed": 0, "failed": 0, "skipped": 0, "rc": rc}
        sigs, whys, ats = {}, {}, {}
        if xml.exists():
            # one state per test id: a test that fails and then errors in its
            # teardown has two <testcase> entries, and counts once, as failed,
            # the way its call failed
            state = {}
            for case in ET.parse(xml).getroot().iter("testcase"):
                cls, fn = case.get("classname"), case.get("name")
                if not fn:  # the empty entry pytest writes when it is interrupted
                    continue
                tid = f"{cls}::{fn}" if cls else fn  # no class: a collection error
                bad = [c for c in case if c.tag in ("failure", "error")]
                if bad:
                    state[tid] = "failed"
                    sigs.setdefault(tid, failure_signature(bad[0], src))
                    if tid not in whys:
                        whys[tid], ats[tid] = failure_reason(bad[0], src)
                elif any(c.tag == "skipped" for c in case):
                    state.setdefault(tid, "skipped")
                else:
                    state.setdefault(tid, "passed")
            for st in state.values():
                counts[st] += 1
            counts["ran"] = sorted(state)
            counts["passed_ids"] = sorted(
                t for t, st in state.items() if st == "passed"
            )
            # every failure by id and how it failed: the report quotes the first
            counts["failed_ids"] = sorted(sigs)
            counts["failed_msgs"] = sigs
            counts["failed_why"] = whys
            counts["failed_at"] = ats
        elif rc:
            counts["failed"] = 1  # collection or the run itself failed
        if rc == 124:
            counts["failed"] = max(counts["failed"], 1)
            counts["timeout"] = True
        self.result["tests"][name] = counts
        self.save()

    # -- servers --------------------------------------------------------------

    def recipe(self):
        """(model path, env, args) of the model's server, from the PR's tree."""
        m = self.m
        if "recipe" in m:
            mod, attr = m["recipe"]
            path = Path(self.args.pr) / "test" / "e2e" / f"{mod}.py"
            spec = importlib.util.spec_from_file_location(mod, path)
            r = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(r)
            return r.MODEL, dict(r.ENV), list(getattr(r, attr))
        return os.environ[m["model_env"]], dict(m["env"]), list(m["args"])

    def model_ready(self):
        """Why this model's server cannot run here, or None."""
        if self.m.get("blocked"):
            return self.m["blocked"]
        if GPU not in self.m.get("gpus", [GPU]):
            return f"the launches cover {', '.join(self.m['gpus'])} only; CI nodes are {GPU}"
        if not self.m.get("paths") or not ("recipe" in self.m or "args" in self.m):
            return "no checkpoint or serving recipe on the CI nodes"
        missing = [p for p in self.m["paths"].values() if not Path(p).exists()]
        if missing:
            return f"checkpoint not on the CI nodes: {', '.join(missing)}"
        return None

    def serve(self, side, mono=True):
        """Start the model's server, its output in logs/<side>.log (``side``: the
        check, and for a check with several servers its side: server-speed-on).
        (process, model path, args); the process is None when it did not start."""
        model, env, args = self.recipe()
        args = [*args, "--host", "127.0.0.1", "--port", str(PORT)]
        if mono:
            args.append("--enable-amd-monokernel")
        log = open(self.logs / f"{side}.log", "w")
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            *args,
        ]
        self.log(f"server {side}: {shlex.join(cmd)}  env={env}")
        p = subprocess.Popen(
            cmd,
            env={**os.environ, **env},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + LAUNCH_TIMEOUT
        while time.time() < deadline:
            if p.poll() is not None:
                self.log(f"server {side} exited {p.returncode} during startup")
                self.start_failure = f"exited {p.returncode} during startup"
                self.stop(p)
                return None, model, args
            try:
                if requests.get(
                    f"http://127.0.0.1:{PORT}/health_generate", timeout=60
                ).ok:
                    self.log(f"server {side} ready")
                    return p, model, args
            except requests.RequestException:
                pass
            time.sleep(10)
        self.log(f"server {side} not ready after {LAUNCH_TIMEOUT}s")
        self.start_failure = f"not ready after {LAUNCH_TIMEOUT} s"
        self.stop(p)
        return None, model, args

    def stop(self, p):
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=120)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        # no shell: `sh -c "pkill -f sglang.launch_server; ..."` matches and kills
        # itself; the bracket keeps the pattern off pkill's own command line too
        subprocess.run(["pkill", "-9", "-f", "sglang[.]launch_server"])
        time.sleep(15)  # let the GPUs' memory drain before the next server

    def routing(self, side):
        """The startup lines that say which steps the launches serve."""
        text = (self.logs / f"{side}.log").read_text(errors="replace")
        lines = sorted(set(re.findall(r"monokernel \S+ on \S+ runs [^\n]*", text)))
        self.result["routing"][side] = lines
        self.save()

    def perf(self, side, model):
        res = self.result["perf"].setdefault(side, {})
        levels = self.m["concurrency"]
        if CONCURRENCY:
            levels = [int(c) for c in CONCURRENCY.split(",")]
            self.result["concurrency"] = levels  # what the report judges
        for c in levels:
            out = self.logs / f"server-speed-{side}-c{c}.jsonl"
            out.unlink(missing_ok=True)
            n = max(c * PROMPTS_PER_SLOT, PROMPTS_PER_SLOT)
            bench = (
                f"python3 -m sglang.benchmark.serving --backend sglang --host 127.0.0.1 "
                f"--port {PORT} --model {shlex.quote(model)} --dataset-name random "
                f"--random-input-len {ISL} --random-output-len {OSL} "
                f"--random-range-ratio {RANGE_RATIO} --max-concurrency {c} "
                f"--num-prompts {n} --warmup-requests {c} --output-file "
            )
            # An untimed pass of the same load first: the shapes a server meets the
            # first time compile then, into caches the next server in this container
            # reuses, so the side timed first would otherwise read 2-5% slower. Its
            # prompts are the timed pass's (one seed), so the radix cache is flushed
            # in between: else about half the timed pass's prefill comes from it.
            warm = self.logs / f"server-speed-{side}-c{c}-warmup.jsonl"
            self.sh(
                bench + str(warm), f"server-speed-{side}-c{c}-warmup", timeout=3 * 3600
            )
            flushed = self.flush_cache()
            self.log(f"flush_cache after the warm-up pass: {flushed}")
            if flushed != 200:
                res[str(c)] = {
                    "error": f"cache not flushed after the warm-up ({flushed})"
                }
                self.save()
                continue
            rc = self.sh(
                bench + str(out), f"server-speed-{side}-c{c}", timeout=3 * 3600
            )
            rows = out.read_text().splitlines() if out.exists() else []
            if rc or not rows:
                res[str(c)] = {"error": f"exit {rc}"}
            else:
                d = json.loads(rows[-1])
                res[str(c)] = {
                    k: d.get(k)
                    for k in (
                        # the metrics the report judges; the others swing too
                        # much with the monokernels
                        "median_tpot_ms",
                        "output_throughput",
                        "completed",
                    )
                }
            self.save()

    def flush_cache(self):
        """Flush the server's radix cache: its status code, or the error. SGLang
        refuses while requests are in flight, so it is retried for a minute."""
        got = None
        for _ in range(6):
            try:
                got = requests.post(
                    f"http://127.0.0.1:{PORT}/flush_cache", timeout=120
                ).status_code
            except requests.RequestException as e:
                got = type(e).__name__
            if got == 200:
                break
            time.sleep(10)
        return got

    def evals(self, side, threads, names):
        res = self.result["accuracy"].setdefault(side, {})
        for name in names:
            log_name = f"server-accuracy-{side}-{name}"
            out = self.logs / log_name
            cmd = (
                f"sgl-eval run {name} --base-url http://127.0.0.1:{PORT}/v1 "
                f"--num-threads {threads} --out-dir {out} "
                + shlex.join(eval_args(self.m, name))
            )
            if NUM_EXAMPLES:
                cmd += f" --num-examples {NUM_EXAMPLES}"
            log_path = self.logs / f"{log_name}.log"
            rc = self.sh(cmd, log_name, timeout=8 * 3600, echo=False)
            log = log_path.read_text(errors="replace")
            if "gated dataset" in log:
                # a gated dataset the job cached with the CI's token: read the cache
                log_path.unlink()
                rc = self.sh(
                    cmd,
                    log_name,
                    env={"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"},
                    timeout=8 * 3600,
                    echo=False,
                )
                log = log_path.read_text(errors="replace")
            metrics = sorted(out.glob("*/metrics.json"))
            # The offline retry fails with datasets' OfflineModeIsEnabled when the
            # token could not fill the cache: the dataset was not run, not lost.
            offline = log.lower().replace(" ", "")
            if "gated dataset" in log or (rc and "offlinemode" in offline):
                res[name] = {
                    "skipped": "gated dataset: the CI needs an HF token for it"
                }
            elif rc or not metrics:
                res[name] = {"error": f"exit {rc}"}
            else:
                d = json.loads(metrics[-1].read_text())
                agg = d.get("aggregate", {})
                # sgl-eval's headline: pass@1 (the mean over repeats) with repeats
                score = agg.get("pass@1", agg.get("score"))
                if d.get("partial") or not d.get("total_completion_tokens"):
                    res[name] = {"error": "no completions (partial or empty run)"}
                else:
                    res[name] = {
                        "score": score,
                        "n_repeats": d.get("n_repeats"),
                        "num_examples": d.get("num_examples"),
                        "no_answer": agg.get("no_answer"),
                        "per_question": per_question(metrics[-1].parent),
                    }
            self.log(f"{side} {name}: {res[name]}")
            self.save()

    def timing(self, side, src):
        """The model's kernel timing scripts on the checkout ``src``."""
        for i, cmd in enumerate(self.m.get("microbench", [])):
            name = f"kernel-speed-{side}-{i}"
            rc = self.sh(cmd, name, cwd=src, timeout=3600)
            tail = (self.logs / f"{name}.log").read_text(errors="replace")[-4000:]
            self.result["kernel_speed"].setdefault(side, []).append(
                {"cmd": cmd, "rc": rc, "tail": tail}
            )
            self.save()

    # -- the run --------------------------------------------------------------

    def monokernel_off_ref_path(self, name):
        """The monokernel-off reference of benchmark ``name`` (or "perf") for this
        model and server recipe: the latest weekly run's off-side result. The
        weekly run writes it, the PR test and the nightly read it. None on a trial
        run (MONO_CI_NUM_EXAMPLES): its few examples neither read nor write it.
        For a benchmark the model has ``eval_args`` for, all of the benchmark's
        sgl-eval arguments are part of the key: a reference measured with others
        is not read."""
        if NUM_EXAMPLES:
            return None
        key = self.recipe()
        if self.m.get("eval_args", {}).get(name):
            key = [key, eval_args(self.m, name)]
        recipe = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        return (
            Path(self.args.cache)
            / "monokernel_off_ref"
            / self.key
            / recipe
            / f"{name}.json"
        )

    def read_monokernel_off_ref(self, names, perf=False):
        """Load the monokernel-off reference of ``names`` (and, with ``perf``, of
        the speed test) into the result as the off side, each marked with the
        image and day it was measured on. Returns the benchmark names found."""
        found = []
        for name in [*names, *(["perf"] if perf else [])]:
            path = self.monokernel_off_ref_path(name)
            if not (path and path.is_file()):
                continue
            got = {**json.loads(path.read_text()), "from_monokernel_off_ref": True}
            if name == "perf":
                self.result["perf"]["off"] = got
            else:
                self.result["accuracy"].setdefault("off", {})[name] = got
                found.append(name)
        self.save()
        return found

    def write_monokernel_off_ref(self, name, got):
        # Only a weekly run writes the reference (slurm_job.sh mounts it writable
        # for CI_MODE=weekly only): PR code runs in this container, and a PR run
        # must not change what other PRs compare against.
        if self.args.mode != "weekly":
            return
        path = self.monokernel_off_ref_path(name)
        if path and got and "error" not in got:
            path.parent.mkdir(parents=True, exist_ok=True)
            stamp = {
                "image": self.result["image"],
                "measured": time.strftime("%Y-%m-%d"),
            }
            # write then rename: a job on the other node may be reading it
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({**got, **stamp}))
            os.replace(tmp, path)
            # The container writes as root; give the files to the shared
            # directory's owner (the runner account), so it can clean them up.
            top = Path(self.args.cache) / "monokernel_off_ref"
            owner = top.stat()
            rel = path.relative_to(top)
            for p in [rel, *rel.parents][:-1]:  # the file and its new dirs, not "."
                os.chown(top / p, owner.st_uid, owner.st_gid)

    def side(self, check, side, mono, perf=False, evals=(), fresh=False):
        """One server of ``check``: its routing lines, then the speed test
        (``perf``: server-speed) or the benchmarks (``evals``: server-accuracy).
        The off side reuses the monokernel-off reference unless ``fresh``, and (in
        the weekly run) makes what it measures the new reference."""
        if side == "off" and not fresh:
            found = self.read_monokernel_off_ref(evals)
            evals = [e for e in evals if e not in found]
        if not (perf or evals):
            self.save()
            return
        tag = f"{check}-{side}"
        p, model, args = self.serve(tag, mono)
        if p is None:
            if perf:
                self.result["perf"][side] = {"error": "server did not start"}
            for name in evals:
                self.result["accuracy"].setdefault(side, {})[name] = {
                    "error": "server did not start"
                }
            self.save()
            return
        try:
            self.routing(tag)
            if perf:
                self.perf(side, model)
            if evals:
                # With the monokernels on, no more requests in flight than the
                # launches cover: wider steps take SGLang's own path, and the score
                # would not be the kernels'. Off, as many as the recipe runs.
                threads = max(self.m["gate_concurrency"], default=1)
                if not mono and "--max-running-requests" in args:
                    threads = int(args[args.index("--max-running-requests") + 1])
                self.evals(side, threads, evals)
        finally:
            self.stop(p)
        if side == "off":
            for name in evals:
                got = self.result["accuracy"]["off"].get(name, {})
                if "score" in got:
                    self.write_monokernel_off_ref(name, got)
            # every measured concurrency, none failed (the dict holds only those)
            off = self.result["perf"].get("off", {})
            if (
                perf
                and off
                and "error" not in off
                and all("error" not in v for v in off.values())
            ):
                self.write_monokernel_off_ref("perf", off)

    def trust_checkouts(self):
        # the checkouts belong to the job's user, not the container's root: git
        # (and so pip's editable install) refuses them otherwise
        self.sh("git config --global --add safe.directory '*'", "setup")

    def run(self):
        a = self.args
        self.trust_checkouts()
        # (its dependencies may move a package the versions below name)
        self.sh(f"pip install -q {SGL_EVAL}", "setup")
        try:
            self.result["versions"] = versions(a.pr, a.base, a.mode)
        except Exception as e:  # never the job's failure
            self.result["versions"] = {}
            self.log(f"Env not read: {type(e).__name__}: {e}")
        self.log("Env:")
        for name, value in self.result["versions"].items():
            self.log(f"  {name}: {value}")
        self.save()
        # why the model's server cannot run here, or None
        why = self.model_ready() if self.key != "common" else None
        if a.mode != "weekly":
            # the weekly run sweeps every width
            os.environ["MONO_CI_QUICK_KERNELS"] = "1"
        res = self.result["checks"]
        failed = None
        for name in self.checks:
            if failed:
                res[name] = {"state": NOT_RUN, "detail": f"`{failed}` failed"}
                continue
            t0 = time.time()
            try:
                state, detail = getattr(self, name.replace("-", "_"))(why)
            except Exception as e:  # an install that failed, a step that raised
                state, detail = FAIL, f"`{type(e).__name__}: {e}`"
            res[name] = {
                "state": state,
                "detail": detail,
                "seconds": round(time.time() - t0),
            }
            self.log(f"check {name}: {state}: {detail}")
            self.save()
            # A PR test stops at its first failed check: a PR whose server does not
            # start fails in minutes, not after its kernel tests and the base side.
            # The nightly and weekly run every check.
            if state == FAIL and a.mode == "pr":
                failed = name
        self.image_baked_fixed_on_main()
        self.save()

    def image_baked_fixed_on_main(self):
        """The image's sgl-amd-mono is an older commit: a unit test that fails there
        and passes on main in the same job was fixed after it, and stays failed
        until SGLang's image takes a newer commit. Such failures warn; one main has
        too, or did not pass, still fails."""
        check = self.result["checks"].get("image-baked-mono-unit-tests", {})
        baked = self.result["tests"].get("image-baked-mono-unit-tests", {})
        main = self.result["tests"].get("unit-tests", {})
        failed = baked.get("failed_ids")
        if check.get("state") != FAIL or not failed or baked.get("rc") != 1:
            return
        if set(failed) <= set(main.get("passed_ids") or []):
            check["state"] = WARN
            check["detail"] += (
                f"<br>All {len(failed)} pass on main: fixed after the image's commit"
            )

    # -- the checks (models.CHECKS): each returns (state, detail) ---------------

    def image_baked_mono(self):
        """The sgl-amd-mono inside the SGLang image, the commit the image installs,
        before main replaces it: (its checkout, the head of the check's result:
        the image and that commit), or (None, why it is not there). SGLang can add a field to an op that this commit does not set;
        the two image-baked-mono checks catch it the day the image changes."""
        src = Path(IMAGE_BAKED_MONO_SRC)
        if not (src / "sgl_amd_mono").is_dir():
            return None, f"no sgl-amd-mono in the image ({src})"
        os.environ["SGLANG_AMD_MONO_CACHE_DIR"] = (
            "/tmp/sgl-amd-mono-cache-image-baked-mono"
        )
        return src, image_baked_head(self.result.get("versions", {}))

    def image_baked_mono_unit_tests(self, why):
        """The image's sgl-amd-mono: every test under its test/unit."""
        src, head = self.image_baked_mono()
        if src is None:
            return WARN, head
        name = "image-baked-mono-unit-tests"
        self.pytest(name, ["test/unit"], 1800, src=src)
        state, text = tests_result(self.result, name)
        return state, head + text

    def image_baked_mono_server_startup(self, why):
        """The model's server on the image's sgl-amd-mono, monokernels on."""
        src, head = self.image_baked_mono()
        if src is None:
            return WARN, head
        if why:
            return WARN, f"not run: {why}"
        if not all((src / "sgl_amd_mono" / p).is_dir() for p in self.m["packages"]):
            return SKIP, head + "that commit predates this model"
        state, text = self.startup("image-baked-mono-server-startup")
        return state, head + text

    def unit_tests(self, why):
        """Every test under test/unit, in the real image on a GPU node: the verdict
        (the CPU job, cpu_tests.py, is a PR's first look, without AITER). A PR
        fails on the failures it adds: a test that fails the same way on its base
        branch is named, and is the base branch's. The base runs first, before any
        of the PR's code, so nothing the PR's tests leave behind reaches it."""
        a = self.args
        if a.mode == "pr":
            try:
                self.install(a.base)
                self.pytest("unit-tests-base", ["test/unit"], 1800, src=a.base)
            except (RuntimeError, ET.ParseError) as e:  # no base: every failure counts
                self.log(f"unit-tests on the base branch: {e}")
        self.install(a.pr)
        self.pytest("unit-tests", ["test/unit"], 1800)
        mine = self.result["tests"].get("unit-tests", {})
        # rc 1: every test ran and some failed; anything else is not comparable
        if a.mode == "pr" and mine.get("rc") == 1 and mine.get("failed_msgs"):
            theirs = self.result["tests"].get("unit-tests-base", {}).get("failed_msgs")
            mine["known_on_base"] = sorted(
                i
                for i, msg in mine["failed_msgs"].items()
                if same_failure(msg, (theirs or {}).get(i))
            )
            self.save()
        return tests_result(self.result, "unit-tests")

    def server_startup(self, why):
        """The PR's (or main's) server with the monokernels on."""
        self.install(self.args.pr)
        if why:
            return WARN, f"not run: {why}"
        state, text = self.startup("server-startup")
        return state, f"TP{self.m.get('tp')}: {text}"

    def server_tests(self, why):
        """The model's server tests in one run. The PR test's stops at the first
        failure: a PR that breaks one is red without the GSM8K and fault tests after
        it, which take up to two hours. The nightly and weekly run them all."""
        if not self.m.get("e2e_tests"):
            return SKIP, "no server tests for this model"
        if why:
            return WARN, f"not run: {why}"
        self.install(self.args.pr)
        self.pytest(
            "server-tests",
            self.m["e2e_tests"],
            self.m.get("server_tests_timeout", 6 * 3600),
            first_failure=self.args.mode == "pr",
        )
        return tests_result(self.result, "server-tests")

    def kernel_tests(self, why):
        """The model's kernel tests; in `common`, the common ones."""
        self.install(self.args.pr)
        if self.key == "common":
            self.pytest("kernel-tests", COMMON_KERNEL_TESTS, 3600)
        elif not self.m.get("kernel_tests"):
            return SKIP, "no kernel tests for this model"
        else:
            self.pytest("kernel-tests", self.m["kernel_tests"], 2 * 3600)
        return tests_result(self.result, "kernel-tests")

    def base_has_package(self):
        """Whether the base branch has the model's packages (not a new model)."""
        return all(
            (Path(self.args.base) / "sgl_amd_mono" / p).is_dir()
            for p in self.m["packages"]
        )

    def kernel_speed(self, why):
        """The model's kernel timing scripts: the timings are shown, not judged; a
        script of the PR that exits non-zero fails the check. A PR
        whose job also measures server-speed (its code changed) times the base
        branch too."""
        a = self.args
        if not self.m.get("microbench"):
            return WARN, "no kernel timing script for this model in CI yet"
        self.install(a.pr)
        self.timing("pr", a.pr)
        sides = "the PR" if a.mode == "pr" else "main"
        if a.mode == "pr" and "server-speed" in self.checks and self.base_has_package():
            try:
                self.install(a.base)
                self.timing("base", a.base)
                sides = "the base branch and the PR"
            except RuntimeError as e:  # server-speed fails on it, not this check
                self.log(f"kernel-speed on the base branch: {e}")
        bad = [x["cmd"] for x in self.result["kernel_speed"]["pr"] if x["rc"]]
        if bad:
            return FAIL, f"failed: `{bad[0]}`"
        return PASS, f"{len(self.m['microbench'])} script(s) on {sides}; output below"

    def server_speed(self, why):
        """The speed test (each after an untimed pass of the same load). A PR: the
        base branch, then the PR, monokernels on. The nightly: main against the
        monokernel-off reference; the weekly run measures that reference."""
        a = self.args
        if not self.m.get("concurrency"):
            return WARN, "no speed test for this model in CI yet"
        if why:
            return WARN, f"not run ({why}): author-provided InferenceX results needed"
        if a.mode == "pr":
            base = self.base_has_package()
            self.result["baseline"] = (
                "base branch, monokernels on" if base else "monokernels off (new model)"
            )
            if base:
                self.install(a.base)
                self.side("server-speed", "base", True, perf=True)
            self.install(a.pr)
            if not base:
                # a new model's speed baseline is SGLang's own path
                self.side("server-speed", "off", False, perf=True)
                self.result["perf"]["base"] = self.result["perf"].pop("off")
            self.side("server-speed", "on", True, perf=True)
        else:
            self.install(a.pr)
            self.side("server-speed", "on", True, perf=True)
            if a.mode == "weekly":
                # the reference the nightly and the PR test read until next week
                self.side("server-speed", "off", False, perf=True, fresh=True)
            else:
                self.read_monokernel_off_ref([], perf=True)
        state, text, _ = speed_result(self.key, self.result)
        return state, text

    def server_accuracy(self, why):
        """The model's benchmarks (``models.evals_for``) with the monokernels on,
        against off: the monokernel-off reference, which the weekly run measures and
        the PR test and the nightly run themselves for a benchmark the reference
        lacks (a new model, or a recipe changed since the weekly run)."""
        a = self.args
        # CI_EXTRA: the run-ci-extra label
        self.result["extra"] = bool(os.environ.get("CI_EXTRA"))
        evals = evals_for(self.m, a.mode, self.result["extra"])
        if not evals:
            return WARN, "no accuracy benchmarks for this model in CI yet"
        if why:
            return WARN, f"not run ({why}): author-provided results needed"
        self.install(a.pr)
        self.side("server-accuracy", "on", True, evals=evals)
        if a.mode != "weekly":
            # no off side where it cannot change the verdict: the on side failed,
            # or the nightly holds the score to the model's fixed baseline
            on = self.result["accuracy"].get("on", {})
            floor = self.m.get("baseline", {}) if a.mode == "nightly" else {}
            evals = [
                e for e in evals if "score" in on.get(e, {}) and floor.get(e) is None
            ]
        self.side(
            "server-accuracy", "off", False, evals=evals, fresh=a.mode == "weekly"
        )
        return accuracy_result(self.key, self.result)

    # -- what the checks share ------------------------------------------------

    def startup_error(self, side):
        """The line of the server's log that says why it stopped: the last
        exception or error line, else its last line."""
        try:
            lines = (self.logs / f"{side}.log").read_text(errors="replace")
        except OSError:
            return "no server log"
        lines = [x.strip() for x in lines.splitlines() if x.strip()]
        for x in reversed(lines):
            if re.search(r"(Error|Exception|error:|Traceback|exit code)", x):
                return x[-300:]
        return lines[-1][-300:] if lines else "empty server log"

    def startup(self, side):
        """A server with the monokernels on (the installed package): it starts, logs
        its routing lines and answers ``STARTUP_REQUESTS`` short requests.
        (PASS or FAIL, what it found)."""
        p, model, _ = self.serve(side, mono=True)
        if p is None:
            why = getattr(self, "start_failure", "")
            if not why.startswith("not ready"):
                why = self.startup_error(side)
            return FAIL, f"the server did not start: {why}"
        try:
            self.routing(side)
            bad = []
            for i in range(STARTUP_REQUESTS):
                try:
                    r = requests.post(
                        f"http://127.0.0.1:{PORT}/generate",
                        json={
                            "text": f"Question {i}: what is {i + 17} * 3? Answer:",
                            "sampling_params": {
                                "max_new_tokens": 64,
                                "temperature": 0,
                            },
                        },
                        timeout=600,
                    )
                    if not (r.ok and r.json().get("text")):
                        bad.append(f"request {i}: HTTP {r.status_code}")
                except requests.RequestException as e:
                    bad.append(f"request {i}: {type(e).__name__}")
            if bad:
                return FAIL, "; ".join(bad[:3])
            routes = self.result["routing"].get(side)
            if not routes:
                return (
                    FAIL,
                    "no monokernel routing logged: every step ran SGLang's own path",
                )
            return PASS, f"{STARTUP_REQUESTS} requests answered; " + "; ".join(
                f"`{x}`" for x in routes
            )
        finally:
            self.stop(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pr", required=True, help="the PR's checkout")
    ap.add_argument("--base", required=True, help="the base branch's checkout")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--cache",
        required=True,
        help="persistent: pip, datasets, the monokernel-off reference",
    )
    ap.add_argument(
        "--checks",
        default="",
        help=f"the job's checks, comma-separated: {', '.join(CHECKS)}",
    )
    ap.add_argument("--mode", choices=("pr", "nightly", "weekly"), default="pr")
    args = ap.parse_args()
    if args.model != "common" and args.model not in MODELS:
        sys.exit(f"unknown model {args.model}")
    unknown = set(args.checks.split(",")) - {*CHECKS, ""}
    if unknown:
        sys.exit(f"unknown checks {sorted(unknown)}; known: {', '.join(CHECKS)}")
    run = Run(args)
    if not run.checks:
        sys.exit(f"--checks names no check: {args.checks!r}")
    try:
        run.run()
    except Exception as e:  # report what ran; the report marks the error
        run.result["error"] = f"{type(e).__name__}: {e}"
        run.log(run.result["error"])
    finally:
        run.result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        run.save()


if __name__ == "__main__":
    main()
