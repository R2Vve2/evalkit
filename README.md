# evalkit

[![CI](https://github.com/R2Vve2/evalkit/actions/workflows/ci.yml/badge.svg)](https://github.com/R2Vve2/evalkit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

**Evaluate LLMs and prompts like an engineer: YAML test suites, deterministic metrics, LLM-as-judge with bias controls, confidence intervals, paired significance tests, HTML reports and a CI gate.**

"The new prompt feels better" is not evidence. evalkit tells you whether a change *really* helped, which cases it broke, and fails your CI when quality drops.

## Quickstart

```bash
pip install -e ".[dev]"
evalkit run suites/capitals.yaml --model anthropic:claude-opus-5-5 --html report.html
evalkit run suites/capitals.yaml --model ollama:qwen2.5:1.5b
evalkit compare runs/<run_a>.json runs/<run_b>.json
```

Try it offline: `examples/prompt_v1.json` and `prompt_v2.json` are two fake "model versions" (v2 fixes three tricky capitals). This is the real output:

```text
$ evalkit run suites/capitals.yaml --model mock:examples/prompt_v1.json
..F...F..F
- Pass rate: 70.0% (95% CI 40.0% to 100.0%, n=10)
- Failed cases: australia, turkey, switzerland

$ evalkit compare runs/<v1>.json runs/<v2>.json
- Pass rate: A 70.0% -> B 100.0%
- Mean score diff (B - A): +0.300, 95% CI [+0.000, +0.600]
- McNemar: A-only passes 0, B-only passes 3, p = 0.250
- Verdict: no significant difference
- Fixes: australia, turkey, switzerland
```

A 30-point jump looks decisive, but with 10 questions and 3 discordant cases the exact test says it could be luck (p = 0.25): you need a bigger suite before claiming v2 is better. That is the point of this tool. The generated HTML report is in [`examples/report_v1.html`](examples/report_v1.html).

## Writing a suite

```yaml
name: contact-extraction
system: Extract the contact as JSON with keys name, email, phone. Reply with JSON only.
metrics:                       # default metrics for every case
  - json_valid
  - type: json_schema
    schema: {type: object, required: [name, email, phone]}
cases:
  - id: signature
    input: "Best regards,\nLina Haddad\nlina@acme.io | 555-0142"
    expected: lina@acme.io
    tags: [hard]
  - id: refund
    input: "I was charged twice, what do I do?"
    metrics:
      - type: llm_judge
        rubric: "Apologises, explains how to get the refund, invents no policy numbers, under 120 words."
      - {type: max_words, value: 150}
dataset: more_cases.jsonl      # optional: load cases from JSONL too
```

## Providers

| Spec | Backend |
|---|---|
| `anthropic:claude-opus-5-5` (any Claude model) | Official Anthropic SDK (`ANTHROPIC_API_KEY` or `ant auth login`) |
| `ollama:<model>` | Local models via Ollama's OpenAI-compatible endpoint |
| `openai-compat:<model>@<base_url>` | vLLM, LM Studio, llama.cpp server, any OpenAI-compatible API |
| `mock:echo`, `mock:answers.json` | Offline, deterministic: for tests and CI |

Responses are cached in SQLite (keyed by model + prompt + settings), so re-running an unchanged suite costs nothing and gives identical results. Cases run concurrently (`--concurrency`).

## Metrics

| Metric | Use it for |
|---|---|
| `exact_match`, `contains`, `not_contains`, `regex` | Short factual answers, required/forbidden content (SQuAD-style normalisation) |
| `token_f1`, `rouge_l` | Overlap with a reference answer (extractive QA, summaries) |
| `json_valid`, `json_schema` | Structured output; tolerant of ```json fences and surrounding prose |
| `max_words` | Length limits |
| `llm_judge` | Open-ended quality against a rubric (1-5 score with reasoning, strict JSON parsing) |
| `pairwise_judge()` | A vs B preference, judged **in both orders**: inconsistent verdicts become a tie, which cancels position bias |

## The statistics (why this is more than a script)

- **Bootstrap 95% confidence interval** on every pass rate: 8/10 is "somewhere between 50% and 100%", and the report says so.
- **Paired comparison** of two runs on the same cases: paired bootstrap of score differences plus an **exact McNemar test** on pass/fail. Only cases where exactly one side passes carry information, and the test uses exactly those.
- **Regressions and fixes** are listed per case, and `--fail-on-regression` turns any regression into a failing build.
- Per-tag pass rates (`tags: [tricky]`) show *where* a model is weak, not just how much.

## In CI

```yaml
- run: evalkit run suites/support.yaml --model anthropic:claude-opus-5-5 --fail-under 0.9 --html report.html
- run: evalkit compare runs/baseline.json runs/latest.json --fail-on-regression
```

## Tests

`pytest -q`: 11 tests covering every metric, judge parsing failures, position-bias cancellation with a deliberately biased judge, bootstrap/McNemar/percentile maths, concurrent suite runs with per-tag summaries, fix/regression detection, the cache, provider specs, JSON-schema failures on a missing key, and the CLI gate exit codes. All offline with the mock provider.

The Claude and Ollama providers were not exercised by the test suite (no API key or local model on the build machine); they use the official Anthropic SDK and the standard chat-completions endpoint respectively.

## License

MIT
