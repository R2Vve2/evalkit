"""Load a YAML suite, run every case concurrently, score it and aggregate the results."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .metrics import METRICS, MetricResult
from .providers import Completion, Provider, Request
from .stats import bootstrap_ci, mcnemar, mean, paired_bootstrap, percentile


@dataclass
class Case:
    id: str
    input: str
    expected: object = None
    metrics: list = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass
class Suite:
    name: str
    cases: list[Case]
    system: str | None = None
    prompt_template: str = "{input}"
    default_metrics: list = field(default_factory=lambda: ["contains"])
    max_tokens: int = 1024
    model: str | None = None
    judge: str | None = None


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases_raw = list(raw.get("cases", []))
    if "dataset" in raw:  # JSONL file with {"id", "input", "expected", ...}
        ds = path.parent / raw["dataset"]
        cases_raw += [json.loads(line) for line in ds.read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = []
    for i, c in enumerate(cases_raw):
        cases.append(Case(id=str(c.get("id", i)), input=c["input"], expected=c.get("expected"),
                          metrics=c.get("metrics", []), tags=c.get("tags", [])))
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("case ids must be unique")
    return Suite(name=raw.get("name", path.stem), cases=cases, system=raw.get("system"),
                 prompt_template=raw.get("prompt_template", "{input}"),
                 default_metrics=raw.get("metrics", ["contains"]), max_tokens=raw.get("max_tokens", 1024),
                 model=raw.get("model"), judge=raw.get("judge"))


def _metric_spec(spec) -> tuple[str, dict]:
    if isinstance(spec, str):
        return spec, {}
    spec = dict(spec)
    return spec.pop("type"), spec


def score_case(case: Case, output: str, metric_specs: list, judge: Provider | None) -> list[MetricResult]:
    results = []
    for spec in metric_specs:
        name, params = _metric_spec(spec)
        if name not in METRICS:
            raise ValueError(f"unknown metric {name!r}; available: {sorted(METRICS)}")
        results.append(METRICS[name](output, expected=case.expected, input=case.input, judge=judge, **params))
    return results


def run_suite(suite: Suite, provider: Provider, judge: Provider | None = None, concurrency: int = 4,
              progress=None) -> dict:
    def one(case: Case) -> dict:
        prompt = suite.prompt_template.format(input=case.input)
        c: Completion = provider.complete(Request(prompt=prompt, system=suite.system, max_tokens=suite.max_tokens))
        metrics = [] if c.error else score_case(case, c.text, case.metrics or suite.default_metrics, judge)
        passed = c.error is None and all(m.passed for m in metrics)
        if progress:
            progress(case.id, passed)
        return {"id": case.id, "input": case.input, "expected": case.expected, "output": c.text,
                "error": c.error, "passed": passed, "tags": case.tags,
                "score": mean([m.score for m in metrics]) if metrics else 0.0,
                "metrics": [asdict(m) for m in metrics], "latency_s": round(c.latency_s, 3),
                "input_tokens": c.input_tokens, "output_tokens": c.output_tokens, "cached": c.cached,
                "stop_reason": c.stop_reason}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(one, suite.cases))
    return {"suite": suite.name, "model": provider.name, "judge": getattr(judge, "name", None),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "wall_s": round(time.perf_counter() - t0, 2), "summary": summarize(rows), "cases": rows}


def summarize(rows: list[dict]) -> dict:
    passes = [1.0 if r["passed"] else 0.0 for r in rows]
    scores = [r["score"] for r in rows]
    lat = [r["latency_s"] for r in rows if not r["cached"]]
    per_metric: dict[str, list[float]] = {}
    for r in rows:
        for m in r["metrics"]:
            per_metric.setdefault(m["name"], []).append(m["score"])
    per_tag: dict[str, list[float]] = {}
    for r in rows:
        for t in r["tags"]:
            per_tag.setdefault(t, []).append(1.0 if r["passed"] else 0.0)
    judge_errors = sum(1 for r in rows for m in r["metrics"] if m.get("judge_error"))
    return {"n": len(rows), "pass_rate": mean(passes), "pass_rate_ci95": bootstrap_ci(passes),
            "mean_score": mean(scores), "errors": sum(1 for r in rows if r["error"]),
            "judge_errors": judge_errors, "cached": sum(1 for r in rows if r["cached"]),
            "metrics": {k: round(mean(v), 4) for k, v in per_metric.items()},
            "tags": {k: round(mean(v), 4) for k, v in per_tag.items()},
            "latency_p50_s": percentile(lat, 0.5), "latency_p95_s": percentile(lat, 0.95),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows)}


def compare_runs(a: dict, b: dict) -> dict:
    """Paired comparison of two runs of the same suite (e.g. old prompt vs new prompt)."""
    by_a = {r["id"]: r for r in a["cases"]}
    by_b = {r["id"]: r for r in b["cases"]}
    common = [i for i in by_a if i in by_b]
    if not common:
        raise ValueError("the runs share no case ids")
    pa = [by_a[i]["passed"] for i in common]
    pb = [by_b[i]["passed"] for i in common]
    return {
        "a": a["model"], "b": b["model"], "n": len(common),
        "pass_rate_a": mean([float(x) for x in pa]), "pass_rate_b": mean([float(x) for x in pb]),
        "score": paired_bootstrap([by_a[i]["score"] for i in common], [by_b[i]["score"] for i in common]),
        "mcnemar": mcnemar(pa, pb),
        "regressions": [i for i in common if by_a[i]["passed"] and not by_b[i]["passed"]],
        "fixes": [i for i in common if not by_a[i]["passed"] and by_b[i]["passed"]],
    }


def save_run(run: dict, out_dir: str | Path = "runs") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in f"{run['suite']}__{run['model']}")
    path = out / f"{safe}__{run['created'].replace(':', '')}.json"
    path.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
