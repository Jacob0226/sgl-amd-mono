# AMD CI

Three rules name everything the AMD CI runs.

**1. A job is one model.** A red job is that model's own problem.

| Workflow | Jobs |
| --- | --- |
| CPU Tests (`cpu-tests.yml`, every push) | `unit-tests (CPU)` |
| PR Test (AMD) (`pr-test-amd.yml`, the `run-ci` label) | `gate`, `plan`, `test (common)`, `test (<model>)`, `report` |
| Nightly (AMD) (`nightly-amd.yml`) | `plan`, `nightly (common)`, `nightly (<model>)`, `report`; on Saturdays `weekly (...)` |

**2. A job runs checks, and there are seven.** A check has the same name in the job
log, the report, `result.json` and the log files (`CHECKS` in `models.py`).

| Check | Runs |
| --- | --- |
| `unit-tests` | `pytest test/unit`, every file: the Python logic (contract, specs, forward drift, digests) |
| `kernel-tests` | the job's kernel test files (`kernel_tests` in `models.py`; `COMMON_KERNEL_TESTS` in `common`) |
| `kernel-speed` | the kernel timing scripts (`microbench`); the timings are shown, not judged |
| `server-startup` | the server with the monokernels on: it starts, logs its routing lines and answers 8 requests |
| `server-tests` | the model's `test/e2e/test_*_server.py` (`e2e_tests`) |
| `server-accuracy` | sgl-eval (GSM8K; GPQA too with `run-ci-extra`; every benchmark weekly), monokernels on against off |
| `server-speed` | median TPOT of a fixed-length load (InferenceX 8k/1k) at every `concurrency` of the model (a loss gates at its `gate_concurrency`): a PR against its base, main against monokernels off |

The nightly and weekly run two more, on the sgl-amd-mono commit baked into the
SGLang image (what a user of that image runs). Each is the check it is named
after, on that commit: `image-baked-mono-unit-tests` (in `common`) and
`image-baked-mono-server-startup` (in a model's job).

**3. One table says which checks a job runs.**

| Job | unit-tests | kernel-tests | kernel-speed | server-startup | server-tests | server-accuracy | server-speed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `unit-tests (CPU)`, every push | ✓ | | | | | | |
| `common`, in every run | ✓ | ✓ | | | | | |
| PR: only the model's tests changed | | ✓ | ✓ | ✓ | ✓ | | |
| PR: shared code changed, or code of more than 3 models | | ✓ | ✓ | ✓ | ✓ | | ✓ |
| PR: the model's own code changed | | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| nightly | | ✓ | ✓ | ✓ | ✓ | ✓ (GSM8K) | |
| weekly | | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

- `common` runs the same two checks in the PR test, the nightly and the weekly: all
  of `test/unit` and every test of the three shared kernel test files, in the SGLang
  image on a GPU node (the nightly and weekly add `image-baked-mono-unit-tests`). Its `unit-tests` is the verdict on the unit tests.
- `unit-tests (CPU)` is a fast first look, on every push, with no label. It runs
  the `test/unit` tests that need neither AITER nor a GPU, against the SGLang
  source of the newest ROCm image: on main (2026-12-07) 562 passed, 14 skipped,
  and 38 need AITER or a GPU. Those 38 are named, not failed, and run in `common`
  after the label. So a green CPU job does not replace `common`.
- A model's job runs them in this order: `[image-baked-mono-server-startup →] server-startup →
  server-tests → kernel-tests → kernel-speed → [server-accuracy → server-speed]`.
- A PR test stops at its first failed check: the checks after it are not run (⏭️),
  and `server-tests` runs with `pytest -x`. The nightly and weekly run every check,
  without `-x`.
- Outside the weekly run, `kernel-tests` runs with `MONO_CI_QUICK_KERNELS=1`: the
  tests that read it (DeepSeek-V4.1's and GLM-5.3's) check the widths they pick as
  representative; the weekly run sweeps every width.
- `scope.py` (PR) and `models.py nightly|weekly` write each job's list;
  `run_model.py --checks` runs it; `report.py` prints one check table a job, one
  row a check. A check that is not in a job's list is not in its table: in the PR
  comment, a sentence under the job's title says why.

## The structure

```
PR CI
├─ unit-tests (CPU)          every push, no label
│    └─ unit-tests ..................... test/unit/*, the tests that need no AITER or GPU
└─ with the run-ci label, on the GPU nodes
   ├─ test (common)          the same checks as nightly (common), less the image-baked one
   │    ├─ unit-tests .................. test/unit/*, in the SGLang image
   │    └─ kernel-tests ................ test/kernels/test_guard_*.py, test_compiled_dispatch.py
   └─ test (<model>)         one per model the PR touches; stops at the first failed check
        ├─ server-startup .............. no test file: start the server, 8 requests
        ├─ server-tests ................ test/e2e/test_<model>_server.py
        ├─ kernel-tests ................ test/kernels/test_<model>_*.py
        ├─ kernel-speed ................ test/kernels/<model>/ timing scripts
        ├─ server-accuracy ............. no test file: GSM8K, monokernels on vs off (the model's own code changed)
        └─ server-speed ................ no test file: load test against the base branch (code changed)

Nightly CI                   main + the newest SGLang image; a failed check stops nothing
├─ nightly (common)
│    ├─ image-baked-mono-unit-tests .... test/unit/* of the sgl-amd-mono in the image
│    ├─ unit-tests ..................... test/unit/*
│    └─ kernel-tests ................... test/kernels/test_guard_*.py, test_compiled_dispatch.py
└─ nightly (<model>)         deepseek_v41, glm53, qwen38_flash_next
     ├─ image-baked-mono-server-startup  the server on the sgl-amd-mono in the image
     ├─ server-startup
     ├─ server-tests ................... test/e2e/test_<model>_server.py
     ├─ kernel-tests ................... test/kernels/test_<model>_*.py
     ├─ kernel-speed
     └─ server-accuracy ................ GSM8K, monokernels on, against the monokernel-off reference (or an off side when it lacks the recipe)

Weekly CI (Saturdays) = nightly + the models marked weekly + server-speed + every benchmark, on and off
```

| Test folder | Check | Job |
| --- | --- | --- |
| `test/unit` | `unit-tests` | `common` (in the image); `unit-tests (CPU)` on every push |
| `test/kernels` | `kernel-tests`, `kernel-speed` | `common` (the 3 shared-code files) and each model's job |
| `test/e2e` | `server-tests` | each model's job |
| none | `server-startup`, `server-speed`, `server-accuracy` | each model's job |

## Running it

- **PR test**: add the `run-ci` label to the PR. The label stays, and every later
  push to the PR runs the test again (cancelling the run on the previous head)
  until a maintainer removes it. Only people with triage access or more can add a
  label, so read a fork PR's code before labelling it, and remove the label if a
  later push needs a second look. Until then each push sets `AMD PR test` to failed
  ("Not run"), from a GitHub-hosted runner, so a PR cannot merge without the test
  once the branch rules require it. Adding the label starts a new run; re-running a
  "Not run" one does not test (the runners check the labels the run started with).
- `run-ci-extra` runs the same and adds GPQA to `server-accuracy` (or tick `extra`
  when running the workflow by hand). GSM8K's short answers cannot show a loss at
  long context; GPQA's long ones can. Use it for a PR that touches attention, the
  KV cache or long sequences.
- Or run the workflow (Actions, "PR Test (AMD)", "Run workflow") with the PR number.
  `models` runs the named models instead of the PR's scope, each with every check;
  `image` pins the SGLang image.
- **Nightly**: Sunday to Friday, on main and the newest SGLang ROCm image: `common`
  and the models marked `nightly` in `models.py` (DeepSeek-V4.1-Flash, GLM-5.3,
  Qwen3.8-Flash-Next). Its `server-accuracy` runs GSM8K with the monokernels on
  against the monokernel-off reference, which catches a loss from a PR that ran no
  `server-accuracy` (more than 3 changed model packages) or from a new image the
  day it lands. It does not run `server-speed`: that runs on every PR that changes
  a model, and in the weekly run. Run by hand, `models` picks the models
  (list `common` for `image-baked-mono-unit-tests`, `unit-tests` and the common
  `kernel-tests`), and `speed` adds `server-speed`. A run from a branch other than `main`, unless
  `weekly` is ticked, has its own concurrency group: it waits for the runners, never cancels a scheduled
  nightly waiting to start, nor is cancelled by one.
- **Weekly**: Saturdays, the nightly's models and those marked `weekly`
  (GLM-5.3-Flash, Qwen3.5-397B-A17B, Qwen3.8-2.4T-A95B, Kimi-K3.1, Muse-Spark,
  MiniMax-M3.1-Flash),
  with every check and every benchmark, monokernels on and off. Its off results are
  the reference the nightly and the PR test read until the next one. A run of the
  nightly workflow with `weekly` ticked writes that reference too, from whichever
  branch it runs, so tick it on `main` only. The deprecated DeepSeek-V4-Pro and
  Kimi-K3 run only when dispatched with `models`.

The PR test sets the `AMD PR test` status on the PR's head commit and keeps one PR
comment up to date with the report; the nightly writes its report to the run's
summary. Each job's logs are in the run's `mono-ci-<model>` artifact, named after
the check (`server-tests.log`, `kernel-tests.xml`, `server-speed-on.log`,
`server-accuracy-on-gsm8k.log`), next to `result.json`, whose `checks` has each
check's state, detail and seconds.

### The report

Top to bottom: the verdict; one table of every check item (a row a job, then the
PR's own checks: CODEOWNERS, Doc, New model); **Env**, once and folded; each job's
checks. A failed job's row names its first failed check, the first failed file
and the first error. Env is what the run ran on, read once by each job at its start
(`result.json["versions"]`; `?` for what it cannot read) and printed in its log: the
sgl-amd-mono commits (tested, the speed baseline, the one baked into the image),
SGLang and its image, AITER, FlyDSL, torch, triton, transformers, Python, ROCm and
the GPU driver, so a red run can be compared with a green one. A job shows Env
fields of its own only where they differ from the report's.

The Result of a check that runs pytest (`unit-tests`, `kernel-tests`,
`server-tests`, `image-baked-mono-unit-tests`) has, in this order: the counts, in
test cases (one a parametrization); in a PR's `unit-tests`, how many of the failed
cases also fail on main; the failed files, each with its failed cases (5 files and
10 cases a file at most; the files that passed are not listed); the first failed
case's error: the root cause, not an exception that wraps it, with the file and
line of the checkout it was raised from; and, when the check failed or warns, a
link to the job's log (the job's page in the report, which reads the run's jobs
once; the run's page in a job's own summary). The two image-baked checks start
with the image and the sgl-amd-mono commit in it. A real `unit-tests` row of a
PR's `common` (the link's run and job ids left out):

| | Check | Result | Time |
|---|---|---|---|
| ⚠️ warn | `unit-tests` | 668 test cases in 26 files: 664 passed, 4 failed<br><br>The same 4 cases also fail on main (`4a15040`).<br><br>Failed files:<br>• `test_glm53_draft.py` (4 cases)<br>&nbsp;&nbsp;&nbsp;&nbsp;`test_the_step_tables_equal_the_torch_ops[seed-2-1]`<br>&nbsp;&nbsp;&nbsp;&nbsp;`test_the_step_tables_equal_the_torch_ops[seed-4-3]`<br>&nbsp;&nbsp;&nbsp;&nbsp;`test_the_step_tables_equal_the_torch_ops[seed-4-4]`<br>&nbsp;&nbsp;&nbsp;&nbsp;`test_the_step_tables_equal_the_torch_ops[seed-8-5]`<br><br>First error msg:<br>`ValueError: mask has unsupported dtype`<br>at `sgl_amd_mono/glm53/tables.py:85`<br><br>[Job log](https://github.com/sgl-project/sgl-amd-mono/actions/runs/RUN/job/JOB) | 3 min |

A real report (from before `test (common)` ran `unit-tests` too):

```markdown
## AMD PR test: ❌ fail

[Run](https://github.com/sgl-project/sgl-amd-mono/actions/runs/47396713586)

| | Check item | Result |
|---|---|---|
| ✅ pass | `test (common)` | 1 check passed |
| ❌ fail | `test (glm53_flash)` | `server-tests` failed: `test_glm53_flash_server.py`: monokernel check violation: layer 21 kda.streams.cosine = 0.947038, bound 0.95 |
| ✅ pass | PR check: CODEOWNERS | not modified |
| ✅ pass | PR check: Doc | no model package changed |
| ✅ pass | PR check: New model | every changed model package is in the CI |

<details><summary>Env</summary>

| | |
|---|---|
| sgl-amd-mono, PR head (tested) | `2bd4024 (2026-12-05)` |
| sgl-amd-mono, main (speed baseline) | `4a15040 (2026-12-03)` |
| sgl-amd-mono, baked into the image (replaced by PR head) | `b444319 (2026-12-03)` |
| SGLang | `9e29fd260f (2026-12-04)` |
| SGLang image | `rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261204` |
| AITER | `09497204a (2026-11-21), 0.1.30.dev314+g09497204a.d20261204` |
| FlyDSL | `0.5.0` |
| torch | `2.11.0+rocm10.0.0` |
| triton | `3.9.0+gitb7ddcf86` |
| transformers | `5.19.0` |
| Python | `3.12.3` |
| ROCm | `10.0.0` |
| amdgpu driver | `6.16.13` |

</details>

### test (common) · node v3-123

| | Check | Result | Time |
|---|---|---|---|
| ✅ pass | `kernel-tests` | 11 test cases in 3 files: all passed | 2 min |

### test (glm53_flash) · node v3-060

| | Check | Result | Time |
|---|---|---|---|
| ✅ pass | `server-startup` | TP4: 8 requests answered; `monokernel glm53_flash_hip on gfx950 runs decode steps of batch size [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] (16 of 22 captured decode graphs); every other step runs the standard path` | 5 min |
| ❌ fail | `server-tests` | 5 test cases in 1 file: 4 passed, **1 failed**<br><br>Failed files:<br>• `test_glm53_flash_server.py` (1 case)<br>&nbsp;&nbsp;&nbsp;&nbsp;`TestMonokernelCheck::test_each_covered_layer_within_its_numerics`<br><br>First error msg:<br>`monokernel check violation: layer 21 kda.streams.cosine = 0.947038, bound 0.95`<br>at `test/e2e/test_glm53_flash_server.py:219` | 13 min |
| ⏭️ not run | `kernel-tests`, `kernel-speed`, `server-accuracy`, `server-speed` | `server-tests` failed | – |
```

The PR test's GPU jobs share the two runners with the nightly and with each
other, so a run can wait hours for one. While it waits or runs, its pending
status says where it stands: `Waiting for a GPU runner: ~N jobs ahead. Will run
...`, then `3/14 done; running <model>; 9 waiting, ~N jobs ahead`. The plan job
sets it, and `queue-status.yml` (every 10 minutes, `queue_status.py`) keeps it
current until the report sets the result. "Ahead" counts the GPU jobs running now
and those queued by older runs; GitHub does not promise to hand queued jobs out
oldest first, so it is an estimate.

The same scheduled pass cancels the scheduled nightly run when a GPU job of it has
waited for a runner more than 12 hours (`NIGHTLY_MAX_QUEUE_HOURS` in
`queue_status.py`) and none of its GPU jobs is running: the nightly's jobs take
about 4.5 GPU hours, so it should end the day it starts, and the next one tests a
newer image. GitHub cancels a whole run, so it waits for a running job to end
rather than kill it. A nightly dispatched by hand and the weekly run are never
cancelled this way.

## The PR test

The CPU job and the GPU jobs are two workflows. `cpu-tests.yml` runs
`unit-tests (CPU)` on every push to a PR, with no label (a `pull_request` run: no
secret, a read-only token; a first-time contributor's run waits for a maintainer's
approval in the Actions tab). It tests against the SGLang commit inside the newest
ROCm image (`image_sglang.py`; `SGLANG_FALLBACK_REF` if Docker Hub cannot be read),
without AITER.

The PR test does not look at it: a PR's status is both checks, `unit-tests (CPU)`
and `AMD PR test`. `unit-tests` in `test (common)` gives the verdict on the unit
tests a few minutes after the label, and a failed `common` keeps the model jobs
from starting.

The GPU jobs start one after another, so a PR that breaks something fails without
holding both GPU runners for hours:

1. `test (common)` runs `unit-tests` and the common `kernel-tests`, as the
   nightly does (about 15 minutes). A unit test that fails the same way on the
   base branch (its `test/unit`, run first, before any of the PR's code) is a
   warning: `kernel-tests` and the model jobs still run. A
   cluster job of `common` that never ran (Slurm, the node) does not stop the
   models either: the job fails, and the model jobs still run.
2. `test (<model>)`, one job a model. GitHub queues them when `common` ends, so on
   a busy day they wait behind jobs queued in the meantime.

### Which models

`scope.py` maps a PR's changed files to models (`models.py`) and gives each its
checks (the table above). The PR test runs every entry but those with
`"pr": False`: a model InferenceX lists as deprecated (DeepSeek-V4-Pro, Kimi-K3),
one InferenceX does not benchmark (Qwen3.8-2.4T-A95B), or one whose checkpoint is
not on the CI nodes and that has no kernel tests of its own (GLM-5.3 MXFP4 TP8,
Kimi-K3 Quark). Entries with kernel tests but no checkpoint on the nodes
(Muse-Spark, MiniMax-M3.1-Flash, GLM-5.3 MXFP4 TP2) stay in; their server checks
warn. A dispatch with
`models` still runs it, and the weekly run runs those it lists. Of the others:

- a model whose own package code (`sgl_amd_mono/<pkg>/`) changed runs every check;
- a change to `sgl_amd_mono/common/`, `sgl_amd_mono/__init__.py` or
  `pyproject.toml` runs every model, with `server-speed` and no
  `server-accuracy` (a model whose own code also changed keeps every check);
- so does each changed model of a PR whose code changes in more than
  `MAX_PACKAGES_MEASURED` (3) model packages (`sgl_amd_mono/<pkg>/`), such as a
  refactor or an API move across packages: `server-accuracy` on every model would
  hold both GPU runners for most of a day. To run it on such a PR anyway, run the
  workflow by hand with `models`;
- a model whose tests changed (`test/...`) but not its package code runs neither:
  the served kernels are the base branch's;
- every PR runs `common`, before any model.

### Sides

Every server is the model's recipe under `test/e2e`, from the PR (or `env` and
`args` in `models.py`, for an entry without a recipe). `run_model.py`
installs each checkout in turn over the image's sgl-amd-mono and serves it on
these sides:

- **base**: the PR's merge-base with its base branch, monokernels on (PR test
  only), so the comparison is the PR's own diff. `kernel-speed` times the base too
  when the job measures `server-speed`;
- **on**: the PR (main in the nightly and weekly), monokernels on;
- **off**: the same build, monokernels off (SGLang's own path). It does not
  depend on the package, so the weekly run's off result for the model's recipe
  (and the model's `eval_args` for the benchmark, if any) is
  kept as the **monokernel-off reference** (`monokernel_off_ref`): the PR test and
  the nightly compare their on scores against it until the next weekly run. The PR
  test and the nightly run the off side themselves only when the reference has
  no entry for the model's recipe (a new model, or a recipe changed since the
  weekly run), and never write the reference. GSM8K with neither a `baseline`
  nor an off score to compare against fails. The reference is on
  shared storage (`$CI_SHARED_DIR/monokernel_off_ref`), since a job can land on
  either node, and the container mounts it directly: writable in the weekly run
  only, read-only in the PR test and the nightly. The weekly run hands the files
  it writes to the directory's owner (the runner account).

`server-speed` is `sglang.benchmark.serving`: random 8k in / 1k out, range ratio
0.8, 10 prompts a slot, each timed pass after an untimed pass of the same load and
a radix-cache flush (`/flush_cache`). The report keeps median TPOT (p50), which
gates, and output throughput, which warns on a loss over 5% at a covered
concurrency; the other serving metrics swing too much with the monokernels to
judge on. With the monokernels on, `server-accuracy` sends no more requests at
once than the launches cover (`gate_concurrency`): a wider step takes SGLang's own
path, and its score would not be the kernels'.

The CI's scripts and `models.py` come from the base branch, so a model package
that `models.py` there does not list (a model new in the PR) is not run: the
report warns ("New model") and the author gives its results by hand until its
entry merges. A model whose entry merged before its package has no base package:
its `server-speed` is compared against the off side.

## The gate

A PR's two statuses fail when a check fails. `unit-tests (CPU)`, its own status:

- `unit-tests (CPU)`: a unit test fails that does not fail the same way on the
  PR's merge-base. `cpu_tests.py` runs `test/unit` on both: a failure the base has
  too, with the same message (paths and addresses masked), is the base branch's and
  is named, not failed; a PR that makes a failing test fail differently (a new
  hash in a drift test, a worse value) is held to it. A test that fails only for
  want of AITER or a GPU is named and left to `common`.

`AMD PR test`:

- `unit-tests` in a PR's `common`: the same rule, in the image. Only when a test
  fails, `run_model.py` runs `test/unit` of the base branch too
  (`run_model.same_failure`, the function the CPU job uses): a failure the base
  has the same way is named in the check's row, which is then a warning; a
  failure the PR adds fails the check. In the nightly and weekly any failure
  fails it;
- `unit-tests`, `kernel-tests`, `server-tests`: a test fails, or the run does not
  finish (pytest timed out, or exited 2, 3, 4 or on a signal); a test file that
  does not import is a failure, and the other files still run;
- `server-startup`: the server does not start, a request fails, or it logs no
  routing (every step ran SGLang's own path);
- `kernel-speed`: a timing script of the PR exits non-zero;
- `server-speed`: median TPOT is more than 5% worse than the base side at a covered
  concurrency (`gate_concurrency`; `PERF_LOSS`: a single run of the same code moves
  ~3.5%), the PR's speed test fails at any concurrency, or it has no result at a
  covered one; a loss at the model's other concurrencies is a warning, and so is
  a base side without a result. Every run of `server-speed` measures the
  model's whole `concurrency` list, so the report shows a [Perf] PR's gain where
  it is, often outside the gate list;
- `server-accuracy`: GSM8K (and GPQA, with `run-ci-extra`) loses significantly with
  the monokernels on: of the questions the on and off runs answer differently, the
  on run gets more wrong, and an exact one-sided McNemar test gives p < 0.05; or
  a side has no per-question results to compare;
- a check raised an error, a check did not run with no failed check before it,
  the job ended before its checks finished, or a job
  never started because `test (common)` failed;
- the PR adds or deletes `.github/CODEOWNERS`, or changes its existing lines (a
  new model's added owner line is a warning for the reviewer).

Before the nightly or weekly run installs main, the two image-baked-mono checks test the
image's own copy (`/sgl-workspace/sgl-amd-mono`): `image-baked-mono-unit-tests` runs its
`test/unit`, and `image-baked-mono-server-startup`, when that commit
serves the model, its server with the monokernels on. A change in SGLang that the
image's commit does not follow, such as a field added to an op, fails them the day
the image picks it up. A failure of the image's unit tests that passes on main in
the same job (`unit-tests`) was fixed after the image's commit: it warns, and
stays until SGLang's image takes a newer sgl-amd-mono.

The nightly and weekly fail the same way on their checks. The nightly holds the
GSM8K on score to the model's `baseline` in `models.py` (below it fails); a model
without one is compared with the monokernel-off reference question by question,
as in the PR test. Each weekly report suggests
baselines (the off score less the benchmark's margin) to copy into `models.py`.
The weekly run gates on GSM8K's on and off test like the PR test; in the weekly,
GPQA, AIME26 and MMMU-Pro have too few questions to gate on (GPQA gates only in a
PR with `run-ci-extra`), so a score more than its `warn` margin below the off
run's is a warning, as is a slowdown with the monokernels on.

Warnings do not fail it: a model without a checkpoint on the CI nodes, a GPU the
nodes do not have, a model whose SGLang support has not merged (`blocked`), a
benchmark the CI cannot run yet, a model package without a `README.md` (Doc), or
a model package `models.py` does not list yet (New model).
Until the CI covers a check, the author runs it and gives the results in the PR,
and the reviewer verifies them. OCRBench and LiveCodeBench are not in the CI yet
(sgl-eval does not run them); SWE-bench Verified stays with the author.

## Infrastructure

- Nodes: two MI355X nodes of a Slurm cluster, kept for this CI. Other CI shares
  their partition, so `slurm_launch.sh` keeps its jobs off the other nodes. That
  `SLURM_EXCLUDE` list is the only place that decides which nodes the CI uses
  (it is in this repo, so every change to it is reviewed here); nothing else
  names a node. A node added to the partition later is not excluded until it is
  added to that list; a node feature or reservation for the CI's two nodes would
  remove that step.
- Runners: two, label `sgl-amd-mono-mi355x` (`runner.sh`), on a cluster host
  that can submit jobs to the partition (a login node or a runner VM; today
  `crs-m2m-cpu-spur-arc-016`, account `z1_sglangci`). A runner takes one job at a
  time and each job takes a whole node, whichever of the two is free, so the two
  nodes run two models at once and never two jobs on one node. The runner's
  `.env` holds no node setting.
- Job-start hook: the repository is public, so a PR could add a workflow of its
  own that names the runners' label. `job_started_hook.sh`, which `runner.sh`
  copies next to the runners and sets as their `ACTIONS_RUNNER_HOOK_JOB_STARTED`,
  refuses every job but `pr-test-amd.yml` and `nightly-amd.yml` as main has them,
  on their own events (a dispatch may run from any branch), and a PR test of a PR
  without `run-ci` or `run-ci-extra`.
  After changing it, `bash runner.sh hook` on the runner host puts the new copy in
  place (the runners read it at each job; no restart). Each verdict in a job's
  log ends with `(hook <hash>)`, the copy's git blob hash: when it differs from
  `git ls-tree origin/main scripts/ci/job_started_hook.sh`, the runners have an
  old copy.
- `slurm_launch.sh` (on the runner) submits `slurm_job.sh` as a whole-node job,
  streams its log and collects its results; `slurm_job.sh` (on the node) fetches
  the PR and base commits onto node-local disk, starts the SGLang ROCm container
  and runs `run_model.py` in it. The CI scripts come from the base branch; only
  the package and its tests come from the PR.
- Image: the newest `rocm/sgl-dev:v*-rocm10-mi35x-YYYYMMDD`, unless the run pins one.
- Checkpoints: under `$CI_MODEL_ROOT` on shared storage (`paths` in `models.py`).
  Shared storage reads too slowly to load servers from, so a job first mirrors its
  model's checkpoints to the node's local disk (once; again when the source's
  config or index changes) and the container sees the mirror at the same paths.
  `CI_STAGE_ONLY=1` makes a job only fill the mirror; for the model `all`
  (`CI_STAGE_ONLY=1 slurm_launch.sh all ...`) it fills
  it with every checkpoint the library supports (`CHECKPOINTS` in `models.py`). A
  checkpoint kept elsewhere on the cluster is listed in the runner account's
  `~/.sgl_amd_mono_ci/checkpoint_sources`, one `<path in models.py> <where it is>`
  a line. A checkpoint on no shared storage has to be downloaded by hand straight
  into each node's mirror (`$CI_NODE_SCRATCH/models/<path in models.py>`); the job
  then uses it as it is (it has no source to re-check it against).
- GPQA is a gated dataset: the job fills its cache with the token in
  `~/.sgl_amd_mono_ci/hf_token` on the runner account, before any PR code runs.

## Adding a model

Add an entry to `MODELS` in `models.py`: its packages, the server (a recipe module
under `test/e2e` and its argument list), the checkpoint paths on the CI nodes, its
kernel and server tests, timing scripts, accuracy benchmarks and concurrencies
(`gate_concurrency`: the ones its launches cover). The top of `models.py` says
which check each field feeds.

## Trial runs

`MONO_CI_NUM_EXAMPLES` (examples a benchmark) and `MONO_CI_CONCURRENCY`
(comma-separated) shorten a run of the CI itself. With `MONO_CI_NUM_EXAMPLES`,
such a run neither reads nor writes the monokernel-off reference.
