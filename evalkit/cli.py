"""`evalkit run|compare`"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .providers import CachedProvider, get_provider
from .report import html_report, markdown_compare, markdown_summary
from .runner import compare_runs, load_suite, run_suite, save_run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="evalkit", description="Evaluate LLMs and prompts with statistics you can trust")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a suite against a model")
    r.add_argument("suite")
    r.add_argument("--model", help="provider spec, e.g. anthropic:claude-opus-5-5 or ollama:qwen2.5:1.5b")
    r.add_argument("--judge", help="provider spec for llm_judge metrics")
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--no-cache", action="store_true")
    r.add_argument("--out", default="runs")
    r.add_argument("--html", help="write an HTML report here")
    r.add_argument("--fail-under", type=float, help="exit 1 if the pass rate is below this (CI gate)")
    c = sub.add_parser("compare", help="paired statistical comparison of two run files")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--fail-on-regression", action="store_true")
    a = p.parse_args(argv)

    if a.cmd == "run":
        suite = load_suite(a.suite)
        spec = a.model or suite.model
        if not spec:
            p.error("no model: pass --model or set `model:` in the suite")
        provider = get_provider(spec)
        judge_spec = a.judge or suite.judge
        judge = get_provider(judge_spec) if judge_spec else None
        if not a.no_cache:
            provider = CachedProvider(provider)
            judge = CachedProvider(judge) if judge else None

        def progress(cid, ok):
            print("." if ok else "F", end="", flush=True)

        run = run_suite(suite, provider, judge, a.concurrency, progress)
        print()
        path = save_run(run, a.out)
        print(markdown_summary(run))
        print(f"\nsaved {path}")
        if a.html:
            Path(a.html).write_text(html_report(run), encoding="utf-8")
            print(f"report {a.html}")
        if a.fail_under is not None and run["summary"]["pass_rate"] < a.fail_under:
            print(f"FAIL: pass rate {run['summary']['pass_rate']:.1%} < {a.fail_under:.1%}", file=sys.stderr)
            return 1
        return 0

    ra = json.loads(Path(a.run_a).read_text(encoding="utf-8"))
    rb = json.loads(Path(a.run_b).read_text(encoding="utf-8"))
    cmp = compare_runs(ra, rb)
    print(markdown_compare(cmp))
    return 1 if a.fail_on_regression and cmp["regressions"] else 0


if __name__ == "__main__":
    sys.exit(main())
