"""Metrics. Each returns MetricResult(score in [0, 1], passed, detail).

Deterministic metrics are cheap and unambiguous; use them whenever the expected output can
be checked by code. LLM-as-judge is for open-ended quality, and it has known biases
(position, verbosity, self-preference) that `pairwise_judge` mitigates by judging both orders.
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from .providers import Provider, Request


@dataclass
class MetricResult:
    name: str
    score: float
    passed: bool
    detail: str = ""
    judge_error: bool = False  # the judge itself failed; the answer was not really graded


def normalize(s: str) -> str:
    """SQuAD-style normalisation: lower-case, drop punctuation and articles, squeeze spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _expected_list(expected) -> list[str]:
    if expected is None:
        return []
    return [str(e) for e in expected] if isinstance(expected, list) else [str(expected)]


def exact_match(output: str, expected, **_) -> MetricResult:
    ok = any(normalize(output) == normalize(e) for e in _expected_list(expected))
    return MetricResult("exact_match", float(ok), ok)


def contains(output: str, expected, **_) -> MetricResult:
    ok = any(normalize(e) in normalize(output) for e in _expected_list(expected))
    return MetricResult("contains", float(ok), ok)


def not_contains(output: str, expected=None, value=None, **_) -> MetricResult:
    banned = _expected_list(value if value is not None else expected)
    hits = [b for b in banned if b.lower() in output.lower()]
    return MetricResult("not_contains", float(not hits), not hits, f"found {hits}" if hits else "")


def regex(output: str, expected=None, pattern: str | None = None, **_) -> MetricResult:
    pat = pattern or str(expected)
    ok = re.search(pat, output, re.IGNORECASE | re.DOTALL) is not None
    return MetricResult("regex", float(ok), ok)


def token_f1(output: str, expected, threshold: float = 0.5, **_) -> MetricResult:
    """Harmonic mean of token precision/recall against the best-matching reference."""
    best = 0.0
    pred = normalize(output).split()
    for ref in _expected_list(expected):
        gold = normalize(ref).split()
        common = sum((Counter(pred) & Counter(gold)).values())
        if common:
            p, r = common / len(pred), common / len(gold)
            best = max(best, 2 * p * r / (p + r))
    return MetricResult("token_f1", best, best >= threshold)


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(output: str, expected, threshold: float = 0.4, **_) -> MetricResult:
    """ROUGE-L F-measure: longest common subsequence rewards keeping words in order."""
    best = 0.0
    pred = normalize(output).split()
    for ref in _expected_list(expected):
        gold = normalize(ref).split()
        lcs = _lcs(pred, gold)
        if lcs:
            p, r = lcs / len(pred), lcs / len(gold)
            best = max(best, 2 * p * r / (p + r))
    return MetricResult("rouge_l", best, best >= threshold)


def extract_json(text: str):
    """Parse JSON from a model reply, tolerating ```json fences and surrounding prose."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", candidate, re.DOTALL)
        if m:
            return json.loads(m.group(1))
        raise


def json_valid(output: str, **_) -> MetricResult:
    try:
        extract_json(output)
        return MetricResult("json_valid", 1.0, True)
    except (json.JSONDecodeError, ValueError) as e:
        return MetricResult("json_valid", 0.0, False, str(e)[:120])


def json_schema(output: str, schema: dict, **_) -> MetricResult:
    import jsonschema

    try:
        data = extract_json(output)
        jsonschema.validate(data, schema)
        return MetricResult("json_schema", 1.0, True)
    except (json.JSONDecodeError, ValueError) as e:
        return MetricResult("json_schema", 0.0, False, f"invalid JSON: {str(e)[:80]}")
    except jsonschema.ValidationError as e:
        return MetricResult("json_schema", 0.0, False, e.message[:160])


def max_words(output: str, value: int, **_) -> MetricResult:
    n = len(output.split())
    return MetricResult("max_words", float(n <= value), n <= value, f"{n} words")


JUDGE_SYSTEM = """You are a strict, fair evaluator. Grade the RESPONSE against the RUBRIC.
Reply with JSON only: {"reasoning": "<one or two sentences>", "score": <integer 1-5>}
1 = fails the rubric, 3 = partially meets it, 5 = fully meets it. Judge content, not length."""


def llm_judge(output: str, judge: Provider | None = None, rubric: str = "", input: str = "",
              expected=None, threshold: int = 4, **_) -> MetricResult:
    if judge is None:
        return MetricResult("llm_judge", 0.0, False, "no judge model configured", judge_error=True)
    ref = f"\nREFERENCE ANSWER (for guidance):\n{expected}\n" if expected else ""
    prompt = f"RUBRIC:\n{rubric}\n\nQUESTION:\n{input}\n{ref}\nRESPONSE:\n{output}"
    c = judge.complete(Request(prompt=prompt, system=JUDGE_SYSTEM, max_tokens=400))
    try:
        data = extract_json(c.text)
        score = int(data["score"])
        if not 1 <= score <= 5:
            raise ValueError
    except (json.JSONDecodeError, ValueError, KeyError, TypeError):
        detail = f"judge error: {c.error}" if c.error else f"unparseable judge reply: {c.text[:100]!r}"
        return MetricResult("llm_judge", 0.0, False, detail, judge_error=True)
    return MetricResult("llm_judge", (score - 1) / 4, score >= threshold,
                        f"{score}/5: {data.get('reasoning', '')}"[:300])


PAIRWISE_SYSTEM = """Compare two responses to the same question using the rubric.
Reply with JSON only: {"reasoning": "<short>", "winner": "A" | "B" | "tie"}"""


def pairwise_judge(question: str, a: str, b: str, judge: Provider, rubric: str = "Which answer is better?") -> str:
    """Judge both orders to cancel position bias. Returns 'A', 'B' or 'tie' (inconsistent = tie)."""
    def ask(first, second):
        c = judge.complete(Request(prompt=f"RUBRIC: {rubric}\n\nQUESTION:\n{question}\n\nRESPONSE A:\n{first}"
                                          f"\n\nRESPONSE B:\n{second}", system=PAIRWISE_SYSTEM, max_tokens=300))
        try:
            return str(extract_json(c.text)["winner"]).strip().upper()
        except (json.JSONDecodeError, ValueError, KeyError, TypeError):
            return "TIE"
    v1 = ask(a, b)
    v2 = {"A": "B", "B": "A"}.get(ask(b, a), "TIE")  # map the swapped verdict back
    return v1 if v1 == v2 and v1 in ("A", "B") else "tie"


METRICS: dict[str, Callable[..., MetricResult]] = {
    "exact_match": exact_match, "contains": contains, "not_contains": not_contains, "regex": regex,
    "token_f1": token_f1, "rouge_l": rouge_l, "json_valid": json_valid, "json_schema": json_schema,
    "max_words": max_words, "llm_judge": llm_judge,
}
