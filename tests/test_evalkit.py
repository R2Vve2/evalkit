import json
from pathlib import Path

import pytest

from evalkit.cli import main
from evalkit.metrics import (
    contains,
    exact_match,
    extract_json,
    json_schema,
    llm_judge,
    pairwise_judge,
    rouge_l,
    token_f1,
)
from evalkit.providers import CachedProvider, MockProvider, Request, get_provider
from evalkit.report import html_report, markdown_summary
from evalkit.runner import compare_runs, load_suite, run_suite
from evalkit.stats import bootstrap_ci, mcnemar, paired_bootstrap, percentile

SUITES = Path(__file__).resolve().parent.parent / "suites"
CAPITALS = {"Egypt": "Cairo", "Japan": "Tokyo", "Australia": "Sydney", "Canada": "Ottawa",
            "Turkey": "Istanbul", "Brazil": "Brasilia", "Nigeria": "Abuja", "Morocco": "Rabat",
            "Saudi Arabia": "Riyadh", "Switzerland": "Zurich"}


def capitals_model(fix: set[str] = frozenset()) -> MockProvider:
    right = {"Australia": "Canberra", "Turkey": "Ankara", "Switzerland": "Bern"}
    return MockProvider({f"capital of {k}?": (right[k] if k in fix else v) for k, v in CAPITALS.items()},
                        default="", name="mock-capitals")


def test_string_metrics():
    assert exact_match("The Cairo.", "cairo").passed
    assert not exact_match("Cairo, Egypt", "Cairo").passed
    assert contains("It is Cairo, Egypt", "cairo").passed
    assert contains("Brasília", ["Brasilia", "Brasília"]).passed
    assert token_f1("the cat sat on the mat", "a cat sat on a mat").score == pytest.approx(1.0)
    assert 0 < token_f1("cat sat", "cat sat on the mat").score < 1
    assert rouge_l("a b c d", "a c d").score > rouge_l("d c b a", "a c d").score


def test_json_metrics_tolerate_fences():
    text = 'Sure!\n```json\n{"name": "Sara", "email": null, "phone": null}\n```'
    assert extract_json(text)["name"] == "Sara"
    schema = {"type": "object", "required": ["name", "email", "phone"],
              "properties": {"name": {"type": "string"}, "email": {"type": ["string", "null"]},
                             "phone": {"type": ["string", "null"]}}, "additionalProperties": False}
    assert json_schema(text, schema=schema).passed
    bad = json_schema('{"name": 5, "email": null, "phone": null}', schema=schema)
    assert not bad.passed and "not of type" in bad.detail


def test_llm_judge_parsing_and_scale():
    judge = MockProvider(default='{"reasoning": "good", "score": 5}')
    r = llm_judge("answer", judge=judge, rubric="be good", input="q")
    assert r.passed and r.score == 1.0
    weak = llm_judge("answer", judge=MockProvider(default='{"score": 2}'), rubric="x")
    assert not weak.passed and weak.score == 0.25
    broken = llm_judge("answer", judge=MockProvider(default="I think it's fine"), rubric="x")
    assert not broken.passed and "unparseable" in broken.detail


def test_pairwise_judge_cancels_position_bias():
    always_first = MockProvider(default='{"winner": "A"}')  # a judge that always prefers position A
    assert pairwise_judge("q", "x", "y", always_first) == "tie"
    consistent = MockProvider({"RESPONSE A:\ngood": '{"winner": "A"}', "RESPONSE A:\nbad": '{"winner": "B"}'},
                              default='{"winner": "tie"}')
    assert pairwise_judge("q", "good", "bad", consistent) == "A"


def test_stats():
    lo, hi = bootstrap_ci([1.0] * 8 + [0.0] * 2)
    assert lo < 0.8 < hi
    res = paired_bootstrap([0.0] * 20, [1.0] * 20)
    assert res["mean_diff"] == 1.0 and res["p_b_better"] == 1.0
    assert mcnemar([True] * 10, [True] * 10)["p_value"] == 1.0
    assert mcnemar([False] * 10, [True] * 10)["p_value"] < 0.01
    assert mcnemar([False, True], [True, False])["p_value"] == 1.0
    assert percentile([1, 2, 3, 4], 0.5) == 2.5


def test_run_suite_and_summary():
    suite = load_suite(SUITES / "capitals.yaml")
    run = run_suite(suite, capitals_model(), concurrency=3)
    s = run["summary"]
    assert s["n"] == 10 and s["pass_rate"] == pytest.approx(0.7)
    assert s["tags"]["tricky"] == pytest.approx(4 / 7, abs=1e-3)
    assert {r["id"] for r in run["cases"] if not r["passed"]} == {"australia", "turkey", "switzerland"}
    assert "FAIL" in html_report(run) and "<script" not in html_report(run)


def test_compare_detects_fixes_and_regressions():
    suite = load_suite(SUITES / "capitals.yaml")
    a = run_suite(suite, capitals_model())
    b = run_suite(suite, capitals_model(fix={"Australia", "Turkey", "Switzerland"}))
    cmp = compare_runs(a, b)
    assert cmp["fixes"] == ["australia", "turkey", "switzerland"] and cmp["regressions"] == []
    assert cmp["pass_rate_b"] == 1.0


def test_cache_avoids_repeat_calls(tmp_path):
    inner = MockProvider(default="x")
    cached = CachedProvider(inner, tmp_path / "c.sqlite")
    cached.complete(Request("hello"))
    c = cached.complete(Request("hello"))
    assert inner.calls == 1 and c.cached
    cached.complete(Request("hello", system="different"))
    assert inner.calls == 2


def test_provider_specs(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"hi": "there"}))
    assert get_provider(f"mock:{f}").complete(Request("hi")).text == "there"
    assert get_provider("ollama:qwen2.5:1.5b").model == "qwen2.5:1.5b"
    with pytest.raises(ValueError):
        get_provider("nope:x")


def test_json_extraction_suite_with_mock():
    suite = load_suite(SUITES / "json_extraction.yaml")
    model = MockProvider({
        "Sara Ahmed": '{"name": "Sara Ahmed", "email": "sara.ahmed@example.com", "phone": null}',
        "Omar": '```json\n{"name": "Omar", "email": null, "phone": "+20 100 555 0199"}\n```',
        "Lina": '{"name": "Lina Haddad", "email": "lina@acme.io"}',  # missing key -> schema failure
        "Mo": '{"name": "Mo", "email": null, "phone": null}'}, default="")
    run = run_suite(suite, model)
    failed = {r["id"] for r in run["cases"] if not r["passed"]}
    assert failed == {"signature"}


def test_cli_run_gate_and_compare(tmp_path, capsys):
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({f"capital of {k}?": v for k, v in CAPITALS.items()}))
    out = tmp_path / "runs"
    code = main(["run", str(SUITES / "capitals.yaml"), "--model", f"mock:{answers}", "--no-cache",
                 "--out", str(out), "--html", str(tmp_path / "r.html"), "--fail-under", "0.9"])
    assert code == 1 and (tmp_path / "r.html").exists()
    answers.write_text(json.dumps({f"capital of {k}?": v for k, v in
                                   {**CAPITALS, "Australia": "Canberra"}.items()}))
    assert main(["run", str(SUITES / "capitals.yaml"), "--model", f"mock:{answers}", "--no-cache",
                 "--out", str(out)]) == 0
    runs = sorted(out.glob("*.json"))
    assert len(runs) >= 1
    capsys.readouterr()
    main(["compare", str(runs[0]), str(runs[-1])])
    assert "McNemar" in capsys.readouterr().out


def test_judge_failures_are_reported_not_hidden(tmp_path):
    """A judge that cannot produce JSON must not look like a model that answers badly."""
    suite = load_suite(SUITES / "support_quality.yaml")
    run = run_suite(suite, MockProvider(default="Sorry about that, contact billing."),
                    judge=MockProvider(default="Looks fine to me"))
    s = run["summary"]
    assert s["judge_errors"] == 3 and s["pass_rate"] == 0.0
    assert all(m["judge_error"] for r in run["cases"] for m in r["metrics"] if m["name"] == "llm_judge")
    assert "judge failed to grade 3" in markdown_summary(run)
    assert "judge failures" in html_report(run)


def test_fully_cached_rerun_reports_cache_not_nan(tmp_path):
    suite = load_suite(SUITES / "capitals.yaml")
    provider = CachedProvider(capitals_model(), tmp_path / "c.sqlite")
    run_suite(suite, provider)
    again = run_suite(suite, provider)
    assert again["summary"]["cached"] == 10
    text = markdown_summary(again)
    assert "all 10 answers served from cache" in text and "nan" not in text.lower()
    assert "nan" not in html_report(again).lower()
