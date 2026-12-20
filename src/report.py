"""Generate an investigation report for the riskiest transactions in the test period.

Usage:
    python -m src.report --data data/raw/paysim_sample.csv --backend template
    python -m src.report --backend anthropic --n 5
    python -m src.report --backend openai --model llama3.1      # local Ollama
    python -m src.report --backend gemini --n 5                 # needs GEMINI_API_KEY
"""
import argparse
import json
from datetime import date

from . import config
from .data import load_transactions, time_split
from .explain import build_cases, shap_contributions
from .llm import LLMError, ResilientExplainer, check_grounding, get_client
from .predict import load_bundle, score_transactions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help="PaySim-format CSV (default: data/raw/paysim.csv)")
    p.add_argument("--n", type=int, default=10, help="How many of the riskiest transactions to report on")
    p.add_argument("--top-k", type=int, default=5, help="SHAP factors per transaction")
    p.add_argument("--backend", default="template", choices=["template", "anthropic", "openai", "gemini"])
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    args = p.parse_args()

    # Create the LLM client first so a missing key or SDK fails in under a second,
    # before any data is loaded or scored.
    try:
        client = get_client(args.backend, args.model, args.base_url)
    except LLMError as e:
        raise SystemExit(f"Error: {e}\nTip: use --backend template for offline reports.")
    explainer = ResilientExplainer(client)  # per-case template fallback if the LLM fails

    df = load_transactions(args.data)
    bundle = load_bundle()
    _, _, test = time_split(df)  # explain the held-out future period only

    scored, X = score_transactions(df, bundle, index=test.index)
    contribs = shap_contributions(bundle, X.loc[scored.index])
    cases, truth = build_cases(scored, X, contribs, n=args.n, top_k=args.top_k)
    fallbacks = 0

    config.REPORT_DIR.mkdir(exist_ok=True)
    md = [
        "# Fraud investigation report",
        f"_Generated {date.today()} | backend: {args.backend} | test-period transactions: {len(scored):,} "
        f"| flagged: {int(scored['flagged'].sum()):,}_",
        "",
        "The Fraud Risk Score is a blend of three models' outputs used for ranking. It is not a calibrated "
        "probability and not proof of fraud. Explanations use only the data shown for each case. "
        "Hour values are simulation-hour buckets, not verified real-world clock times.",
    ]
    if truth:
        md.append(f"\nGround truth check: {sum(truth.values())} of the top {len(cases)} were labelled "
                  "fraud in the dataset (labels are never shown to the explainer).")

    for i, case in enumerate(cases, 1):
        t, s = case["transaction"], case["scores"]
        print(f"[{i}/{len(cases)}] explaining row {case['row_id']} (risk {s['risk_score']:.3f})")
        text, note = explainer.explain(case)  # only this one case is ever sent to the LLM
        bad = check_grounding(text, case)

        md += [
            f"\n---\n\n## {i}. {t['type']} of {t['amount']:,.2f}: {t['nameOrig']} -> {t['nameDest']}",
            f"Risk score **{s['risk_score']:.3f}** (XGBoost {s['xgb_prob']:.3f}, Random Forest "
            f"{s['rf_prob']:.3f}, anomaly {s['anomaly_score']:.3f}) | step {t['step']} | "
            f"{'FLAGGED' if s['flagged'] else 'not flagged'}",
        ]
        if case["row_id"] in truth:
            md.append(f"Ground truth: {'fraud' if truth[case['row_id']] else 'legitimate'}")
        md += ["", text]
        if note:
            fallbacks += 1
            print(f"    note: {note}")
            md.append(f"\n> Note: {note}")
        if bad:
            md.append(f"\n> Warning: these numbers in the text were not found in the case data: {', '.join(bad)}")

    out_md = config.REPORT_DIR / "investigation_report.md"
    out_md.write_text("\n".join(md) + "\n")
    (config.REPORT_DIR / "cases.json").write_text(json.dumps(cases, indent=2))
    if fallbacks:
        print(f"\n{fallbacks} of {len(cases)} explanations used the offline template fallback.")
    print(f"\nWrote {out_md}")


if __name__ == "__main__":
    main()
