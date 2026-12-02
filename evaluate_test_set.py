#!/usr/bin/env python3
"""Standalone evaluation of held-out test logs (`test_logs.jsonl`).

Computes and exports:
  1. Task success rate across the entire test set (with 95% template bootstrap CI)
  2. Average latency across the entire test set (total, retrieval, agent + median/p95/min/max)
  3. Failure analysis across all tasks (summary by category/domain/template + per-failed-task CSV)

Usage:
  python evaluate_test_set.py --out runs/final_study_01
  python evaluate_test_set.py --logs runs/mock/test_logs.jsonl --save-dir runs/mock_eval
  python evaluate_test_set.py --logs runs/mock/test_logs.jsonl --no-save
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from adak.evaluate import analyse, build_failure_analysis, compute_test_metrics


def load_logs(path: str) -> pd.DataFrame:
    if path.endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_json(path, lines=True)


def format_console_summary(metrics: dict, failed_df: pd.DataFrame) -> str:
    sr_ev = metrics["task_success_rate"]["evaluated"]
    sr_all = metrics["task_success_rate"]["all_tasks"]
    lat = metrics["latency_all_tasks"]
    fail = metrics["failure_analysis"]

    lines = [
        "=" * 72,
        "RINGKASAN EVALUASI TEST SET",
        "=" * 72,
        f"Total task test set       : {metrics['total_tasks']} (templates: {metrics['n_templates']})",
        f"Task dievaluasi (non-infra): {metrics['evaluated_tasks']} | Infra error: {metrics['infra_error_tasks']}",
        "",
        "1. TASK SUCCESS RATE (SELURUH TEST SET)",
    ]
    if sr_ev["mean"] is not None:
        lines.append(
            f"   - Evaluated test set   : {sr_ev['mean']*100:.2f}% "
            f"[95% CI: {sr_ev['ci_95_low']*100:.2f}%, {sr_ev['ci_95_high']*100:.2f}%] "
            f"({sr_ev['n_success']}/{sr_ev['n']} sukses)"
        )
    if sr_all["rate"] is not None:
        lines.append(
            f"   - Seluruh task test set: {sr_all['rate']*100:.2f}% "
            f"({sr_all['n_success']}/{sr_all['n']} sukses)"
        )
    for gname, g in metrics["task_success_rate"]["by_domain_group"].items():
        lines.append(
            f"   - {gname:<21}: {g['mean']*100:.2f}% "
            f"[{g['ci_95_low']*100:.2f}%, {g['ci_95_high']*100:.2f}%] "
            f"({g['n_success']}/{g['n']})"
        )
    wo = metrics["task_success_rate"].get("writes_only")
    if wo:
        lines.append(
            f"   - Task butuh write     : {wo['mean']*100:.2f}% "
            f"[{wo['ci_95_low']*100:.2f}%, {wo['ci_95_high']*100:.2f}%] "
            f"({wo['n_success']}/{wo['n']})"
        )

    lines += ["", "2. RATA-RATA LATENCY (SELURUH TEST SET)"]
    for label, key in [
        ("Total latency (s)", "total_latency_s"),
        ("Retrieval latency (s)", "retrieval_latency_s"),
        ("Agent latency (s)", "agent_latency_s"),
    ]:
        st = lat.get(key)
        if st:
            lines.append(
                f"   - {label:<21}: mean={st['mean_s']:.4f}s "
                f"[95% CI: {st['ci_95_low_s']:.4f}, {st['ci_95_high_s']:.4f}] | "
                f"median={st['median_s']:.4f}s | p95={st['p95_s']:.4f}s | "
                f"min={st['min_s']:.4f}s | max={st['max_s']:.4f}s (n={st['n']})"
            )

    lines += [
        "",
        "3. ANALISIS KEGAGALAN (SELURUH TASK)",
        f"   - Total gagal (non-success): {fail['n_failed_including_infra']}/{fail['total_tasks']} "
        f"({(fail['n_failed_including_infra']/max(fail['total_tasks'],1))*100:.2f}%)",
    ]
    for item in fail["categories_all_tasks"]:
        if item["category"] == "success":
            lines.append(f"   - {item['category']:<36}: {item['count']:>4} ({item['pct_all_tasks']:.1f}% dari seluruh task)")
        else:
            lines.append(
                f"   - {item['category']:<36}: {item['count']:>4} "
                f"({item['pct_all_tasks']:.1f}% dari seluruh task | {item['pct_failed_tasks']:.1f}% dari kegagalan)"
            )

    failing_tpls = [t for t in fail["by_template"] if t["n_failed_including_infra"] > 0]
    if failing_tpls:
        lines.append("")
        lines.append("   Top template dengan kegagalan terbanyak:")
        for t in failing_tpls[:10]:
            lines.append(
                f"   - {t['base_template']} (#dom={t['n_domains']}): "
                f"gagal {t['n_failed_including_infra']}/{t['total_tasks']} "
                f"(success {t['success_rate_all_tasks']*100:.1f}%, dominan={t['dominant_failure_category']})"
            )

    lines.append(f"   - Baris task gagal tercatat di failed_df: {len(failed_df)}")
    lines.append("=" * 72)
    return "\n".join(lines)


def evaluate_logs(logs_path: str, save_dir: str | None, bootstrap_B: int = 2000, write_report: bool = False) -> tuple[dict, pd.DataFrame, pd.DataFrame, str]:
    logs = load_logs(logs_path)
    metrics = compute_test_metrics(logs, B=bootstrap_B)
    _, task_df, failed_df = build_failure_analysis(logs)
    report_md, _ = analyse(logs, B=bootstrap_B)

    if save_dir:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "test_metrics_summary.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
        task_df.to_csv(out / "test_task_level.csv", index=False)
        failed_df.to_csv(out / "test_failed_tasks.csv", index=False)
        if write_report:
            (out / "report.md").write_text(report_md, encoding="utf-8")
        else:
            (out / "failure_analysis_report.md").write_text(report_md, encoding="utf-8")

    return metrics, task_df, failed_df, report_md


def main():
    ap = argparse.ArgumentParser(description="Evaluate held-out test set metrics & all-task failure analysis.")
    ap.add_argument("--out", default=None, help="Run directory containing test_logs.jsonl (e.g., runs/exp1)")
    ap.add_argument("--logs", default=None, help="Direct path to test_logs.jsonl (or CSV)")
    ap.add_argument("--save-dir", default=None, help="Directory to save summary JSON, CSVs, and markdown report")
    ap.add_argument("--B", type=int, default=2000, help="Bootstrap resamples (default: 2000)")
    ap.add_argument("--write-report", action="store_true", help="Also overwrite report.md in save-dir")
    ap.add_argument("--no-save", action="store_true", help="Print summary only without writing files")
    args = ap.parse_args()

    logs_path = args.logs or (os.path.join(args.out, "test_logs.jsonl") if args.out else "runs/exp1/test_logs.jsonl")
    if not os.path.exists(logs_path):
        raise SystemExit(f"Log file not found: {logs_path}")

    save_dir = None if args.no_save else (args.save_dir or args.out or os.path.dirname(os.path.abspath(logs_path)))
    metrics, _, failed_df, _ = evaluate_logs(logs_path, save_dir=save_dir, bootstrap_B=args.B, write_report=args.write_report)
    print(format_console_summary(metrics, failed_df))
    if save_dir:
        print(f"Saved outputs to: {save_dir}")


if __name__ == "__main__":
    main()
