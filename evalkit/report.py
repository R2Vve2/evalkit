"""Self-contained HTML report and a markdown summary (for PR comments / CI logs)."""

from __future__ import annotations

import html
import json
import math


def _latency(s: dict) -> str:
    if math.isnan(s['latency_p50_s']):
        return f"all {s['n']} answers served from cache"
    cached = f" ({s['cached']} cached)" if s.get('cached') else ""
    return f"p50 {s['latency_p50_s']:.2f}s, p95 {s['latency_p95_s']:.2f}s{cached}"


def markdown_summary(run: dict) -> str:
    s = run["summary"]
    lo, hi = s["pass_rate_ci95"]
    lines = [f"### {run['suite']} on `{run['model']}`", "",
             f"- **Pass rate:** {s['pass_rate']:.1%} (95% CI {lo:.1%} to {hi:.1%}, n={s['n']})",
             f"- **Mean score:** {s['mean_score']:.3f} | errors: {s['errors']}",
             f"- **Latency:** {_latency(s)}",
             f"- **Tokens:** {s['input_tokens']:,} in / {s['output_tokens']:,} out", ""]
    if s.get("judge_errors"):
        lines += [f"> **Warning:** the judge failed to grade {s['judge_errors']} answer(s) "
                  "(no reply or no valid JSON). "
                  "Those cases count as failures, so the pass rate understates the model: "
                  "use a stronger judge or check the judge's replies in the report.", ""]
    if s["metrics"]:
        lines += ["| Metric | Mean |", "|---|---|"] + [f"| {k} | {v:.3f} |" for k, v in s["metrics"].items()]
    failed = [r for r in run["cases"] if not r["passed"]]
    if failed:
        lines += ["", "**Failed cases:** " + ", ".join(f"`{r['id']}`" for r in failed[:30])]
    return "\n".join(lines)


def markdown_compare(cmp: dict) -> str:
    sc, mc = cmp["score"], cmp["mcnemar"]
    verdict = ("B is significantly better" if mc["p_value"] < 0.05 and cmp["pass_rate_b"] > cmp["pass_rate_a"]
               else "A is significantly better" if mc["p_value"] < 0.05
               else "no significant difference")
    return "\n".join([
        f"### `{cmp['a']}` (A) vs `{cmp['b']}` (B) on {cmp['n']} shared cases", "",
        f"- Pass rate: A {cmp['pass_rate_a']:.1%} -> B {cmp['pass_rate_b']:.1%}",
        f"- Mean score diff (B - A): {sc['mean_diff']:+.3f}, 95% CI [{sc['ci95'][0]:+.3f}, {sc['ci95'][1]:+.3f}]",
        f"- McNemar: A-only passes {mc['a_only']}, B-only passes {mc['b_only']}, p = {mc['p_value']:.3f}",
        f"- **Verdict:** {verdict}",
        f"- Regressions: {', '.join(cmp['regressions']) or 'none'}",
        f"- Fixes: {', '.join(cmp['fixes']) or 'none'}"])


def html_report(run: dict) -> str:
    s = run["summary"]
    esc = html.escape
    rows = []
    for r in run["cases"]:
        badge = '<span class="ok">PASS</span>' if r["passed"] else '<span class="bad">FAIL</span>'
        mets = "<br>".join(f"{esc(m['name'])}: {m['score']:.2f} {esc(m['detail'])}" for m in r["metrics"])
        expected = esc(json.dumps(r["expected"], ensure_ascii=False)) if r["expected"] is not None else ""
        rows.append(f"<tr><td>{badge}</td><td><code>{esc(r['id'])}</code></td>"
                    f"<td><details><summary>{esc(r['input'][:80])}</summary><pre>{esc(r['input'])}</pre></details></td>"
                    f"<td><pre>{esc(r['output'] or (r['error'] or ''))}</pre></td><td>{expected}</td>"
                    f"<td>{mets}</td><td>{r['latency_s']:.2f}s</td></tr>")
    lo, hi = s["pass_rate_ci95"]
    p50 = "cached" if math.isnan(s["latency_p50_s"]) else f"{s['latency_p50_s']:.2f}s"
    judge_card = (f'<div class="card"><b class="bad">{s["judge_errors"]}</b><span>judge failures</span></div>'
                  if s.get("judge_errors") else "")
    metric_cards = "".join(f'<div class="card"><b>{v:.3f}</b><span>{esc(k)}</span></div>'
                           for k, v in s["metrics"].items())
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{esc(run['suite'])} eval</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem;color:#1d1d1f;background:#fafafa}}
h1{{margin-bottom:.2rem}} .sub{{color:#666;margin-bottom:1.5rem}}
.cards{{display:flex;gap:1rem;flex-wrap:wrap;margin-bottom:1.5rem}}
.card{{background:#fff;border:1px solid #e3e3e3;border-radius:10px;padding:.8rem 1.1rem;min-width:120px}}
.card b{{display:block;font-size:1.5rem}} .card span{{color:#666;font-size:.85rem}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:.9rem}}
td,th{{border-bottom:1px solid #eee;padding:.5rem;vertical-align:top;text-align:left}}
pre{{white-space:pre-wrap;margin:0;max-width:420px}} .ok{{color:#0a7d32;font-weight:600}}
.bad{{color:#c0262d;font-weight:600}}
</style></head><body>
<h1>{esc(run['suite'])}</h1><div class="sub">model <code>{esc(run['model'])}</code>
{f" · judge <code>{esc(run['judge'])}</code>" if run.get('judge') else ""} · {esc(run['created'])}</div>
<div class="cards"><div class="card"><b>{s['pass_rate']:.1%}</b><span>pass rate (95% CI {lo:.0%}–{hi:.0%})</span></div>
<div class="card"><b>{s['n']}</b><span>cases</span></div><div class="card"><b>{s['errors']}</b><span>errors</span></div>
<div class="card"><b>{p50}</b><span>p50 latency</span></div>{judge_card}{metric_cards}</div>
<table><tr><th></th><th>id</th><th>input</th><th>output</th><th>expected</th><th>metrics</th><th>latency</th></tr>
{''.join(rows)}</table></body></html>"""
