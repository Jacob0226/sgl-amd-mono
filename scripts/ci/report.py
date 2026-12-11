"""Judge the checks of an AMD PR test or nightly job, and write the run's report:
one table a job, one row a check (``models.CHECKS``).

    python scripts/ci/report.py --scope scope.json --results results/ --out report.md
    python scripts/ci/report.py --results results/ --model deepseek_v41   # one job
    python scripts/ci/report.py --nightly --results results/ --out report.md

run_model.py calls the ``*_result`` functions as each check ends and keeps their
verdict in ``result.json["checks"]``; the report prints those rows: the verdict,
one table of every check item (a row a job), what the run ran on (Env, once), then
each job's checks. Exits 1 when a
check fails. A check that could not run here (no checkpoint on the CI nodes, a
gated dataset) is a warning: its numbers come from the author, as the PR review
guideline asks until the CI covers them.

server-accuracy compares the monokernels on and off, on the same build and server
recipe. GSM8K gates: an exact one-sided McNemar test on the questions the two runs
answer differently fails a significant loss with the monokernels on. The other
benchmarks only warn.
"""

import argparse
import json
import os
import re
import sys
import urllib.request
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (  # noqa: E402
    ALPHA,
    BASELINE_MARGIN,
    CHECKS,
    EVALS,
    EXTRA_EVALS,
    MODELS,
    PERF_LOSS,
    evals_for,
)

PASS, WARN, FAIL = "pass", "warn", "fail"
# a check an earlier check's failure stopped (the PR test), or a job that never
# started: no verdict of its own
NOT_RUN = "not_run"
# a check with nothing to run for this model (no server tests, no kernel tests)
SKIP = "skip"

ICON = {
    PASS: "✅ pass",
    WARN: "⚠️ warn",
    FAIL: "❌ fail",
    NOT_RUN: "⏭️ not run",
    SKIP: "➖ skip",
}
MARKER = "<!-- sgl-amd-mono-ci -->"


def worst(*states):
    return FAIL if FAIL in states else WARN if WARN in states else PASS


def mcnemar(off, on):
    """(lost, gained, p): questions right off and wrong on, the reverse, and the
    exact one-sided p-value of losing at least ``lost`` of the ``lost + gained``
    discordant questions by chance."""
    common = off.keys() & on.keys()
    lost = sum(1 for q in common if round(off[q]) and not round(on[q]))
    gained = sum(1 for q in common if not round(off[q]) and round(on[q]))
    n = lost + gained
    p = sum(comb(n, k) for k in range(lost, n + 1)) / 2**n if n else 1.0
    return lost, gained, p


def accuracy_result(key, r):
    """server-accuracy: each benchmark's on score against the off score (or, in
    the nightly, the model's fixed ``baseline``)."""
    m = MODELS.get(key, {})
    pr = r.get("mode", "pr") == "pr"
    acc = r.get("accuracy", {})
    states, parts = [], []
    for name in evals_for(m, r.get("mode", "pr"), r.get("extra")):
        on = acc.get("on", {}).get(name, {})
        off = acc.get("off", {}).get(name, {})
        spec = EVALS[name]
        # in a PR run, the run-ci-extra benchmarks gate like GSM8K
        gate = spec.get("gate") or (pr and name in EXTRA_EVALS)
        if "skipped" in on:
            states.append(WARN)
            parts.append(f"{name}: not run ({on['skipped']})")
            continue
        if "score" not in on:
            states.append(FAIL if gate else WARN)
            parts.append(f"{name}: monokernels on: {on.get('error', 'no result')}")
            continue
        # the nightly holds the on score to the model's fixed baseline, if it has one
        floor = m.get("baseline", {}).get(name)
        if r.get("mode") == "nightly" and floor is not None:
            low = on["score"] < floor
            states.append((FAIL if spec.get("gate") else WARN) if low else PASS)
            parts.append(
                f"{name}: on {on['score']:.4f}, baseline {floor:.4f}"
                + (" (below the baseline)" if low else "")
            )
            continue
        if "score" not in off:
            states.append(FAIL if gate else WARN)
            why = off.get(
                "error", off.get("skipped", "no monokernel-off reference yet")
            )
            parts.append(
                f"{name}: on {on['score']:.4f} (no baseline or off score: {why})"
            )
            continue
        head = f"{name}: off {off['score']:.4f} → on {on['score']:.4f}"
        if off.get("from_monokernel_off_ref"):
            head += (
                f" (off: the monokernel-off reference of"
                f" {off.get('measured', 'an earlier weekly run')})"
            )
        if gate and not (off.get("per_question") and on.get("per_question")):
            states.append(FAIL)
            parts.append(f"{head}; no per-question results to compare")
        elif gate:
            lost, gained, p = mcnemar(
                off.get("per_question", {}), on.get("per_question", {})
            )
            bad = lost > gained and p < ALPHA
            states.append(FAIL if bad else PASS)
            parts.append(
                f"{head}; {lost} lost / {gained} gained, p={p:.3f}"
                + (f" < {ALPHA}: significant loss" if bad else "")
            )
        else:
            low = on["score"] < off["score"] - spec["warn"]
            states.append(WARN if low else PASS)
            parts.append(
                f"{head}"
                + (f" (more than {spec['warn']} lower; warning)" if low else "")
            )
    return worst(*states), " · ".join(parts)


def speed_result(key, r):
    """server-speed: (state, text, the table's rows). The PR test: base side (the
    PR's merge-base) → PR, both monokernels on, with the loss gate. Nightly and
    weekly: monokernels off → on, for the record. Only median TPOT gates: a loss
    over PERF_LOSS at a covered concurrency (``gate_concurrency``) fails a PR, at
    the others it warns. A speed test that failed fails the check at any
    concurrency; one that was not measured fails it at a covered concurrency.
    Output throughput is shown, and a loss over PERF_LOSS at a covered concurrency
    warns. The other serving metrics swing too much with
    the monokernels to judge on."""
    m = MODELS.get(key, {})
    nightly = r.get("mode") in ("nightly", "weekly")
    perf = r.get("perf", {})
    base, new = perf.get("off" if nightly else "base", {}), perf.get("on", {})
    if "error" in new:
        return FAIL, f"monokernels on: {new['error']}", []
    # rows: (conc, base TPOT, new TPOT, TPOT gain, base tok/s, new tok/s, note)
    rows, states = [], []
    # (a trial run measures the concurrencies MONO_CI_CONCURRENCY names)
    for c in r.get("concurrency") or m["concurrency"]:
        p, b = new.get(str(c), {}), base.get(str(c), {})
        bt, pt = b.get("output_throughput"), p.get("output_throughput")
        covered = c in m["gate_concurrency"]
        if not p.get("median_tpot_ms"):
            # the PR's server or its speed test failed there, or it never ran
            states.append(FAIL if covered or "error" in p else WARN)
            rows.append(
                (
                    c,
                    b.get("median_tpot_ms"),
                    None,
                    None,
                    bt,
                    pt,
                    p.get("error", "no result"),
                )
            )
            continue
        if not b.get("median_tpot_ms"):
            states.append(WARN)
            rows.append((c, None, p["median_tpot_ms"], None, bt, pt, "no base result"))
            continue
        gain = b["median_tpot_ms"] / p["median_tpot_ms"] - 1
        note = ""
        if gain < -PERF_LOSS:
            states.append(FAIL if covered and not nightly else WARN)
            note = f"TPOT {-gain:.1%} worse" + (
                "" if covered and not nightly else " (warning)"
            )
        if covered:
            if bt and pt and pt / bt - 1 < -PERF_LOSS:
                states.append(WARN)
                note = "; ".join(
                    x for x in (note, f"throughput {pt / bt - 1:+.1%} (warning)") if x
                )
        rows.append((c, b["median_tpot_ms"], p["median_tpot_ms"], gain, bt, pt, note))
    summary = ", ".join(
        f"conc {c}: {b:.2f} → {p:.2f} ms ({1 + g:.2f}×)"
        for c, b, p, g, *_ in rows
        if g is not None
    )
    if nightly:
        rule = "monokernels off → on; a loss warns"
        sides = "off → on"
    else:
        rule = f"no loss over {PERF_LOSS:.0%} at conc {m['gate_concurrency']}"
        if r.get("concurrency"):
            rule += f"; a trial run of conc {r['concurrency']} alone"
        sides = "base → PR"
    return (
        worst(PASS, *states),
        f"median TPOT, {sides}: {summary or 'n/a'} ({rule})",
        rows,
    )


def _test_file(test_id):
    """test.e2e.test_x_server.TestY::test_z -> test_x_server.py"""
    parts = test_id.split("::")[0].split(".")
    if len(parts) > 1 and parts[-1][:1].isupper():
        parts = parts[:-1]  # a unittest class
    return parts[-1] + ".py"


def _test_case(test_id):
    """test.e2e.test_x_server.TestY::test_z[a] -> TestY::test_z[a]; a function's
    id -> its name."""
    module, _, name = test_id.partition("::")
    cls = module.rsplit(".", 1)[-1]
    return f"{cls}::{name}" if cls[:1].isupper() else name or test_id


def _code(text):
    """``text`` as a code span inside a table cell."""
    return "`" + " ".join(str(text).split()).replace("`", "'").replace("|", "\\|") + "`"


MAX_FILES, MAX_CASES = 5, 10
BR, INDENT = "<br>", "&nbsp;" * 4


def tests_result(r, name):
    """The verdict of a check that is one pytest run (unit-tests, kernel-tests,
    server-tests) and its Result cell, from ``result["tests"][name]``: the counts
    (test cases, one a parametrization); in a PR's unit-tests, how many of the
    failures the base branch has too; the failed files and their cases; the first
    failed case's error. A PR's unit-tests whose failures all fail the same way on the base
    branch is a warning."""
    c = r.get("tests", {}).get(name)
    if c is None:
        return FAIL, "did not run: none of its test files is in the checkout"
    failed = c.get("failed_ids")
    if failed is None and not c["failed"]:
        failed = []
    if failed is None:  # pytest wrote no junit XML
        how = "timed out" if c.get("timeout") else f"exited {c.get('rc')}"
        return FAIL, f"**no results**: pytest {how}; see the job log"
    if not (c["passed"] or c["skipped"] or failed) and c.get("rc") == 5:
        # every file was there, and the selection ran nothing: a renamed test
        return FAIL, "no test selected"
    known = [i for i in c.get("known_on_base") or [] if i in failed]
    state = PASS if not failed else WARN if len(known) == len(failed) else FAIL
    # 2 interrupted, 3 internal error, 4 usage error, a signal: not every test ran
    aborted = c.get("rc") not in (None, 0, 1, 5, 124)
    if c.get("timeout") or aborted:
        state = FAIL
    n = len(failed)
    counts = [f"{c['passed']} passed" if c["passed"] else ""]
    counts.append((f"**{n} failed**" if state == FAIL else f"{n} failed") if n else "")
    counts.append(f"{c['skipped']} skipped" if c["skipped"] else "")
    counts = [x for x in counts if x]
    total = c["passed"] + n + c["skipped"]
    files = {_test_file(i) for i in c.get("ran", [])}
    out = [
        f"{total} test case{'s' * (total != 1)} in {len(files)} "
        f"file{'s' * (len(files) != 1)}: "
        + ("all passed" if counts == [f"{total} passed"] else ", ".join(counts))
        + (" (timed out)" if c.get("timeout") else "")
        + (f" (**pytest exited {c['rc']}**: not every test ran)" if aborted else "")
    ]
    if not failed:
        return state, out[0]
    if known:
        sha = str(r.get("versions", {}).get("sgl-amd-mono base") or "").split()
        on = "on main" + (f" ({_code(sha[0])})" if sha else "")
        k = len(known)
        if k == n:
            same = (
                f"The same {n} cases also fail" if n > 1 else "The same case also fails"
            )
        else:
            same = f"{k} of these {n} cases also fail{'s' * (k == 1)}"
        out += ["", f"{same} {on}."]
    by_file = {}
    for i in failed:
        by_file.setdefault(_test_file(i), []).append(_test_case(i))
    out += ["", "Failed files:"]
    for f, cases in list(by_file.items())[:MAX_FILES]:
        out.append(f"• {_code(f)} ({len(cases)} case{'s' * (len(cases) != 1)})")
        out += [INDENT + _code(x) for x in cases[:MAX_CASES]]
        if len(cases) > MAX_CASES:
            out.append(f"{INDENT}and {len(cases) - MAX_CASES} more (see the job log)")
    if len(by_file) > MAX_FILES:
        out.append(f"and {len(by_file) - MAX_FILES} more files (see the job log)")
    _, why, at = first_failure(c)
    if why:
        out += ["", "First error msg:", _code(why)] + (
            [f"at {_code(at)}"] if at else []
        )
    return state, BR.join(out)


def first_failure(c):
    """A pytest run's first failed test, one the base branch does not have if there
    is one: (its file, its error, where it was raised)."""
    known = set(c.get("known_on_base") or [])
    for i in sorted(c.get("failed_ids") or [], key=lambda i: i in known)[:1]:
        why = (c.get("failed_why") or c.get("failed_msgs") or {}).get(i, "")
        return _test_file(i), why[:300], (c.get("failed_at") or {}).get(i, "")
    return "", "", ""


# What a job ran on (``result.json["versions"]``, run_model.versions): (the key, its
# label in a PR test, its label in the nightly and weekly), in the order shown.
ENV = [
    ("sgl-amd-mono", "sgl-amd-mono, PR head (tested)", "sgl-amd-mono, main (tested)"),
    ("sgl-amd-mono base", "sgl-amd-mono, main (speed baseline)", None),
    (
        "sgl-amd-mono baked into the image",
        "sgl-amd-mono, baked into the image (replaced by PR head)",
        "sgl-amd-mono, baked into the image (tested by the image-baked-mono checks)",
    ),
    *((k, k, k) for k in ("SGLang", "SGLang image", "AITER", "FlyDSL", "torch")),
    *((k, k, k) for k in ("triton", "transformers", "Python", "ROCm", "amdgpu driver")),
]
COMMIT = re.compile(r"([0-9a-f]{7,40}) (\d{4}-\d{2}-\d{2})\b")


def env_rows(r):
    """[(label, value)] of a job's versions: a commit as "sha (date)", without its
    title; an installed version as it is."""
    v, pr = r.get("versions", {}), r.get("mode", "pr") == "pr"
    rows = []
    for key, in_pr, on_main in ENV:
        label, value = (in_pr if pr else on_main), str(v.get(key, ""))
        if not (label and value):
            continue
        if hit := COMMIT.match(value):
            value = f"{hit[1]} ({hit[2]})"
        elif hit := COMMIT.search(value):  # "version (sha date title)": AITER, FlyDSL
            value = f"{hit[1]} ({hit[2]}), {value.split(' (')[0]}"
        rows.append((label, value.replace("`", "'")))
    return rows


def env_block(rows):
    """The Env block: one table, folded."""
    if not rows:
        return []
    table = [f"| {label} | `{value}` |" for label, value in rows]
    return [
        "<details><summary>Env</summary>",
        "",
        "| | |",
        "|---|---|",
        *table,
        "",
        "</details>",
        "",
    ]


def job_name(key, r, run="test"):
    """The job's name in the workflow: ``test (glm53)``, ``nightly (glm53)``."""
    mode = r.get("mode")
    return f"{mode if mode in ('nightly', 'weekly') else run} ({key})"


def job_summary(key, r):
    """A job's row of the result table: (state, text). A failed job names its first
    failed check and why."""
    if r.get("not_run"):
        return FAIL, f"not run: {r['not_run']}"
    checks = r.get("checks", {})
    for name, c in checks.items():
        if c["state"] == FAIL:
            f, why, _ = first_failure(r.get("tests", {}).get(name, {}))
            why = f"`{f}`: {why}" if why else c.get("detail", "")
            return FAIL, f"`{name}` failed: {why[:300]}"
    if r.get("error") or not checks:
        return FAIL, r.get("error") or "the job ran no check"
    for name, c in checks.items():
        if c["state"] == NOT_RUN:
            return FAIL, f"`{name}` did not run: {c.get('detail', '')}"
    done = [c for c in checks.values() if c["state"] in (PASS, WARN)]
    warned = [n for n, c in checks.items() if c["state"] == WARN]
    passed = len(done) - len(warned)
    text = f"{passed} check{'s' * (passed != 1)} passed"
    if warned:
        return WARN, f"{text}; warnings: {', '.join(f'`{n}`' for n in warned)}"
    return PASS, text


def run_url():
    """This workflow run's page, in a job of GitHub Actions; else ""."""
    e = os.environ
    if not e.get("GITHUB_RUN_ID"):
        return ""
    return f"{e['GITHUB_SERVER_URL']}/{e['GITHUB_REPOSITORY']}/actions/runs/{e['GITHUB_RUN_ID']}"


def job_urls():
    """{job name: its page} of this workflow run, from one API call; {} when it
    cannot be read (the links then go to the run)."""
    e = os.environ
    try:
        req = urllib.request.Request(
            f"{e.get('GITHUB_API_URL', 'https://api.github.com')}/repos/"
            f"{e['GITHUB_REPOSITORY']}/actions/runs/{e['GITHUB_RUN_ID']}/jobs?per_page=100",
            headers={
                "Authorization": f"Bearer {e.get('GH_TOKEN') or e['GITHUB_TOKEN']}",
                "Accept": "application/vnd.github+json",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as got:
            return {j["name"]: j["html_url"] for j in json.load(got)["jobs"]}
    except Exception as err:
        print(
            f"could not read the run's jobs ({type(err).__name__}: {err})",
            file=sys.stderr,
        )
        return {}


def job_section(key, r, why="", env=None, run="test", log_url=""):
    """A job's detail: its name and node, then one table, one row for each check the
    job was given (``result.json["checks"]``), in the order they ran. ``why``: why
    the PR runs the model (scope.py), shown when it says something. ``env``: the
    report's Env rows; the job shows only where it differs. Without ``env`` (a
    job's own summary) it shows its whole Env block. ``log_url``: the job's page,
    linked from a pytest check that failed or warns."""
    node = "-".join(str(r.get("node", "")).split("-")[-2:])
    lines = [f"### {job_name(key, r, run)}" + (f" · node {node}" if node else ""), ""]
    if r.get("not_run"):
        # `common` failed: this one never started
        return "\n".join([*lines, f"⏭️ Not run: {r['not_run']}."])
    if why and why not in ("requested", "every PR runs it before its models"):
        lines += [f"Runs because {why}.", ""]
    if str(r.get("baseline", "")).startswith("monokernels off"):
        lines += [f"Speed baseline: {r['baseline']}.", ""]
    mine = env_rows(r)
    if env is None:
        lines += env_block(mine)
    elif differs := [x for x in mine if x not in env]:
        lines += [
            "Env differs here: "
            + " · ".join(f"{label} `{value}`" for label, value in differs),
            "",
        ]
    checks = r.get("checks", {})
    if r.get("error") or not checks:
        lines += [f"❌ {r.get('error') or 'the job ran no check'}", ""]
    if checks:
        lines += ["| | Check | Result | Time |", "|---|---|---|---|"]
    skipped = []  # consecutive checks an earlier failure kept from running: one row
    for name, c in [*checks.items(), (None, None)]:
        if c and c["state"] == NOT_RUN:
            skipped.append((name, c))
            continue
        if skipped:
            names = ", ".join(f"`{n}`" for n, _ in skipped)
            lines.append(
                f"| {ICON[NOT_RUN]} | {names} | {_cell(skipped[0][1].get('detail', ''))} | – |"
            )
            skipped = []
        if c:
            secs = c.get("seconds")
            detail = c.get("detail", "")
            if log_url and name in r.get("tests", {}) and c["state"] in (FAIL, WARN):
                detail += f"{BR}{BR}[Job log]({log_url})"
            lines.append(
                f"| {ICON[c['state']]} | `{name}` | {_cell(detail)} "
                f"| {f'{max(1, round(secs / 60))} min' if secs is not None else '–'} |"
            )
    if r.get("mode") == "weekly":
        off = r.get("accuracy", {}).get("off", {})
        floors = {
            name: round(v["score"] - BASELINE_MARGIN.get(name, 0), 4)
            for name, v in off.items()
            if isinstance(v, dict) and "score" in v
        }
        if floors:
            lines += [
                "",
                f"Suggested `baseline` for `{key}` in `models.py` (off score less the margin): "
                f"`{json.dumps(floors)}`",
            ]
    rows = speed_result(key, r)[2] if r.get("perf", {}).get("on") else []
    if rows:
        left, right = (
            ("off", "on") if r.get("mode") in ("nightly", "weekly") else ("base", "PR")
        )
        lines += [
            "",
            "<details><summary>server-speed (InferenceX fixed length: 8k/1k, range ratio 0.8)</summary>",
            "",
            f"| conc | {left} TPOT p50 (ms) | {right} TPOT p50 (ms) | speedup | {left} tok/s | {right} tok/s | |",
            "|---|---|---|---|---|---|---|",
        ]
        for c, b, p, g, bt, pt, note in rows:
            fmt = lambda v: f"{v:.2f}" if v is not None else "–"  # noqa: E731
            sp = f"{1 + g:.3f}×" if g is not None else "–"
            lines.append(
                f"| {c} | {fmt(b)} | {fmt(p)} | {sp} | {fmt(bt)} | {fmt(pt)} | {note} |"
            )
        lines.append("\n</details>")
    main = r.get("mode") in ("nightly", "weekly")
    for side, label in (("base", "base"), ("pr", "main" if main else "PR")):
        for x in r.get("kernel_speed", {}).get(side, []):
            tail = "\n".join(x["tail"].splitlines()[-25:])
            lines += [
                "",
                f"<details><summary>kernel-speed, {label}: <code>{x['cmd']}</code> (exit {x['rc']})</summary>",
                "",
                "```",
                tail,
                "```",
                "</details>",
            ]
    return "\n".join(lines)


def report(title, run_url, jobs, rule_rows=(), run="test", notes=(), urls=None):
    """The whole report: (state, markdown). The verdict, one table of every check
    item (a row a job, then the PR's own checks), the Env block once, then each
    job's detail. ``jobs``: [(key, result, why)]."""
    rows = [(f"`{job_name(k, r, run)}`", *job_summary(k, r)) for k, r, _ in jobs]
    rows += rule_rows
    overall = worst(*(s for _, s, _ in rows))
    # the Env of the first job that read it; a job shows where its own differs
    env = next((e for _, r, _ in jobs if (e := env_rows(r))), [])
    lines = [MARKER, f"## {title}: {ICON[overall]}", ""]
    if run_url:
        lines += [f"[Run]({run_url})", ""]
    lines += ["| | Check item | Result |", "|---|---|---|"]
    lines += [f"| {ICON[s]} | {n} | {_cell(t)} |" for n, s, t in rows]
    lines += ["", *env_block(env), *notes]
    for key, r, why in jobs:
        log_url = (urls or {}).get(job_name(key, r, run)) or run_url
        lines += [job_section(key, r, why, env, run, log_url), ""]
    return overall, "\n".join(lines).rstrip("\n") + "\n"


def _cell(text):
    """``text`` as one cell of a markdown table."""
    return " ".join(str(text).split()).replace("|", "\\|")


def best_gain(key, r):
    """The best median-TPOT gain, base → PR, over the concurrencies the job
    measured, and where: (gain, concurrency), or None. A [Perf] PR's gain is often
    at a concurrency outside the gate list."""
    m, perf = MODELS.get(key, {}), r.get("perf", {})
    base, new = perf.get("base", {}), perf.get("on", {})
    gains = [
        (base[str(c)]["median_tpot_ms"] / new[str(c)]["median_tpot_ms"] - 1, c)
        for c in r.get("concurrency") or m.get("concurrency", [])
        if isinstance(base.get(str(c)), dict)
        and isinstance(new.get(str(c)), dict)
        and base[str(c)].get("median_tpot_ms")
        and new[str(c)].get("median_tpot_ms")
    ]
    return max(gains, default=None)


# Set by --not-run: why the jobs without a result never started (an earlier job of
# the PR test failed)
NOT_RUN_WHY = ""


def load(results: Path, key):
    p = results / key / "result.json"
    if not p.exists():
        if NOT_RUN_WHY:
            return {"model": key, "not_run": NOT_RUN_WHY}
        return {"model": key, "error": "no result.json: the job did not finish"}
    r = json.loads(p.read_text())
    if not (r.get("finished") or r.get("error")):
        r["error"] = (
            "the job ended before its checks finished (its time limit, or the cluster)"
        )
    # a row for every check of the job, and no other
    assert set(r.get("checks", {})) <= set(CHECKS), sorted(r["checks"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--scope")
    ap.add_argument(
        "--nightly",
        action="store_true",
        help="every model in --results (nightly or weekly)",
    )
    ap.add_argument("--title", default="AMD nightly (main)")
    ap.add_argument(
        "--expect",
        default="",
        help="nightly: the models the run started, comma-separated (one without a result fails)",
    )
    ap.add_argument("--model", help="judge one model only (its job's status)")
    ap.add_argument("--run-url", default="")
    ap.add_argument("--out")
    ap.add_argument(
        "--not-run",
        default="",
        help="PR test: why the jobs without a result never started (an earlier job failed)",
    )
    args = ap.parse_args()
    global NOT_RUN_WHY
    NOT_RUN_WHY = args.not_run
    results = Path(args.results)

    if args.model:
        r = load(results, args.model)
        print(job_section(args.model, r, log_url=run_url()))
        sys.exit(1 if job_summary(args.model, r)[0] == FAIL else 0)

    if args.nightly:
        found = (
            {p.name for p in results.iterdir() if p.is_dir()}
            if results.is_dir()
            else set()
        )
        keys = sorted(found | {k for k in args.expect.split(",") if k})
        jobs = [(k, load(results, k), "") for k in keys]
        # (a result names its run; a run without one is the nightly)
        run = next((r["mode"] for _, r, _ in jobs if r.get("mode")), "nightly")
        notes = []
        if not any("server-speed" in r.get("checks", {}) for _, r, _ in jobs):
            notes = [
                "The nightly does not run `server-speed`. It runs on every PR that "
                "changes a model, and on main every Saturday (the weekly run).",
                "",
            ]
        overall, text = report(
            args.title, args.run_url, jobs, run=run, notes=notes, urls=job_urls()
        )
    else:
        scope = json.loads(Path(args.scope).read_text())
        rules = scope["rules"]
        jobs = [
            (k, load(results, k), scope["models"][k]["why"])
            for k in sorted(scope["models"])
        ]
        # the PR's own checks, last: what its file list alone decides (scope.py)
        rule_rows = [
            ("PR check: CODEOWNERS", *rules["codeowners"]),
            ("PR check: Doc", *rules["doc"]),
        ]
        if "new_model" in rules:
            rule_rows.append(("PR check: New model", *rules["new_model"]))
        notes = []
        if scope["needs_gain"]:
            gains = {
                k: g
                for k, r, _ in jobs
                if k in MODELS and (g := best_gain(k, r)) is not None
            }
            if gains:
                k, (g, c) = max(gains.items(), key=lambda kv: kv[1])
                notes = [
                    f"`[{scope['title_type']}]` PR: the best median-TPOT gain measured "
                    f"here is {g:+.1%} (`{k}`, at conc {c}), for reference; the author's "
                    "numbers in the PR are what show the speedup.",
                    "",
                ]
        overall, text = report(
            "AMD PR test",
            args.run_url,
            jobs,
            rule_rows=rule_rows,
            notes=notes,
            urls=job_urls(),
        )
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    sys.exit(1 if overall == FAIL else 0)


if __name__ == "__main__":
    main()
