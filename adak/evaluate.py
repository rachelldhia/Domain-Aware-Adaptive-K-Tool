"""Held-out analysis (Section 3.2.8): template-level bootstrap CIs, H1-H3, latency, and failure coding."""
from __future__ import annotations

import ast
import numpy as np
import pandas as pd

try:
    from scipy.stats import spearmanr as _scipy_spearmanr
except ImportError:
    _scipy_spearmanr = None


def _spearman_rho(x, y) -> float:
    """Compute Spearman rank correlation without requiring SciPy at import time."""
    if _scipy_spearmanr is not None:
        return float(_scipy_spearmanr(x, y)[0])
    pair = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"),
                         "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(pair) < 2 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return float("nan")
    rx = pair["x"].rank(method="average")
    ry = pair["y"].rank(method="average")
    return float(rx.corr(ry))


def has_infra_error(val) -> bool:
    """Return True only when an infra_error value is non-null and non-empty."""
    return val is not None and pd.notna(val) and bool(str(val).strip())


def _infra_mask(df: pd.DataFrame) -> pd.Series:
    if "infra_error" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["infra_error"].apply(has_infra_error)


def _as_list(val) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, (tuple, np.ndarray)):
        return list(val)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    s = str(val).strip()
    if not s:
        return []
    try:
        parsed = ast.literal_eval(s)
        return list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
    except Exception:
        return [s]


def _tool_domain_from_id(tool_id: str) -> str:
    """Infer WorkBench domain prefix from normalised tool id."""
    for prefix in (
        "customer_relationship_manager",
        "project_management",
        "company_directory",
        "analytics",
        "calendar",
        "email",
    ):
        if tool_id.startswith(prefix + "_"):
            return prefix
    return tool_id.split("_", 1)[0] if "_" in tool_id else "unknown"


def failure_category(r) -> str:
    if has_infra_error(r.get("infra_error")):
        return "infra_error"
    if bool(r["success"]):
        return "success"
    d_om = not bool(r["complete_domain"])
    t_om = bool(r["write_tool_omitted_in_selected_domain"])
    if d_om and t_om:
        return "domain+tool_omission"
    if d_om:
        return "domain_omission"
    if t_om:
        return "tool_omission_in_selected_domain"
    return "execution_error_or_read_tool_omission"  # read-tool needs are not observable from ground truth


def failure_stage(category: str) -> str:
    """Map descriptive failure category to pipeline stage."""
    return {
        "success": "none",
        "infra_error": "infra",
        "domain_omission": "stage_1_domain_gate",
        "tool_omission_in_selected_domain": "stage_2_tool_threshold",
        "domain+tool_omission": "stage_1_and_2_retrieval",
        "execution_error_or_read_tool_omission": "stage_3_agent_execution",
    }.get(category, "unknown")


def boot(df: pd.DataFrame, stat, B: int, seed: int = 0):
    """Cluster bootstrap: resample base_template groups (10 tasks share a template)."""
    if df.empty or B <= 0:
        return (np.nan, np.nan)
    groups = [g.index.to_numpy() for _, g in df.groupby("base_template")]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(stat(df.loc[np.concatenate([groups[i] for i in pick])]))
    vals = np.array(vals, dtype=float)
    return np.nanpercentile(vals, [2.5, 97.5]) if np.isfinite(vals).any() else (np.nan, np.nan)


def mean_ci(df: pd.DataFrame, col: str, B: int):
    """Fast cluster bootstrap for means, retaining base_template-level resampling."""
    if col not in df:
        return (np.nan, np.nan, np.nan, 0)
    ok = df[df[col].notna()]
    if ok.empty:
        return (np.nan, np.nan, np.nan, 0)
    vals = pd.to_numeric(ok[col], errors="coerce")
    ok = ok[vals.notna()].assign(**{col: vals[vals.notna()]})
    if ok.empty:
        return (np.nan, np.nan, np.nan, 0)
    if B <= 0:
        m = float(ok[col].mean())
        return (m, m, m, len(ok))
    if "base_template" in ok.columns and ok["base_template"].nunique() > 0:
        g = ok.groupby("base_template")[col].agg(["sum", "count"]).to_numpy(dtype=float)
    else:
        arr = ok[col].to_numpy(dtype=float)
        g = np.column_stack([arr, np.ones_like(arr)])
    rng = np.random.default_rng(0)
    choices = rng.integers(0, len(g), size=(B, len(g)))
    sampled = g[choices]
    means = sampled[:, :, 0].sum(axis=1) / sampled[:, :, 1].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(ok[col].mean()), float(lo), float(hi), len(ok)


def fmt(m, lo, hi, n=None, pct=False):
    if np.isnan(m):
        return "n/a"
    k = 100 if pct else 1
    s = f"{m*k:.1f}% [{lo*k:.1f}, {hi*k:.1f}]" if pct else f"{m:.3g} [{lo:.3g}, {hi:.3g}]"
    return s + (f" (n={n})" if n is not None else "")


METRICS = [
    ("Task success rate", "success", True),
    ("Domain recall", "domain_recall", True),
    ("Complete-domain coverage", "complete_domain", True),
    ("Write-tool coverage", "write_cov", True),
    ("Complete write-tool coverage", "complete_write", True),
    ("Side-effect rate", "side_effects", True),
    ("|S(q)|", "n_tools", False),
    ("Tool-definition tokens", "def_tokens", False),
    ("Definition-token ratio vs full catalogue", "token_ratio", False),
    ("Input tokens", "input_tokens", False),
    ("Output tokens", "output_tokens", False),
    ("Total tokens", "total_tokens", False),
    ("Retrieval latency (s)", "retrieval_latency", False),
    ("Agent latency (s)", "agent_latency", False),
    ("Total latency (s)", "latency", False),
]


def _with_derived_agent_latency(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure `agent_latency` is available when `latency` and `retrieval_latency` exist."""
    out = df.copy()
    if "agent_latency" in out.columns:
        ag = pd.to_numeric(out["agent_latency"], errors="coerce")
        if ag.notna().all():
            out["agent_latency"] = ag
            return out
        if "latency" in out.columns and "retrieval_latency" in out.columns:
            fallback = (
                pd.to_numeric(out["latency"], errors="coerce")
                - pd.to_numeric(out["retrieval_latency"], errors="coerce")
            ).clip(lower=0.0)
            out["agent_latency"] = ag.fillna(fallback)
        return out
    if "latency" in out.columns and "retrieval_latency" in out.columns:
        out["agent_latency"] = (
            pd.to_numeric(out["latency"], errors="coerce")
            - pd.to_numeric(out["retrieval_latency"], errors="coerce")
        ).clip(lower=0.0)
    return out


def latency_summary(df: pd.DataFrame, col: str, B: int = 2000) -> dict | None:
    """Compute distribution statistics (mean, 95% CI, std, median, p95, min, max) for a latency column."""
    if col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if s.empty:
        return None
    mean_v, lo, hi, n = mean_ci(df, col, B)
    return {
        "n": int(n),
        "mean_s": float(mean_v),
        "ci_95_low_s": float(lo),
        "ci_95_high_s": float(hi),
        "std_s": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        "median_s": float(s.median()),
        "p95_s": float(np.percentile(s, 95)),
        "min_s": float(s.min()),
        "max_s": float(s.max()),
        "total_sum_s": float(s.sum()),
    }


def metric_table(df: pd.DataFrame, B: int) -> str:
    work = _with_derived_agent_latency(df)
    rows = ["| Metric | Mean [95% CI, template bootstrap] |", "|---|---|"]
    for name, col, pct in METRICS:
        if col not in work:
            continue
        m, lo, hi, n = mean_ci(work.assign(**{col: work[col].astype(float)}), col, B)
        rows.append(f"| {name} | {fmt(m, lo, hi, n, pct)} |")
    return "\n".join(rows)


def build_failure_analysis(logs: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Compute task-level and aggregated failure analysis across all tasks."""
    df = _with_derived_agent_latency(logs.reset_index(drop=True))
    df["failure_category"] = df.apply(failure_category, axis=1)
    df["failure_stage"] = df["failure_category"].map(failure_stage)

    missing_doms_col = []
    missing_writes_col = []
    missing_writes_in_sel_dom_col = []
    missing_writes_due_to_dom_col = []

    for _, r in df.iterrows():
        t_doms = _as_list(r.get("true_domains"))
        p_doms = set(_as_list(r.get("pred_domains")))
        w_tools = _as_list(r.get("write_tools"))
        s_tools = set(_as_list(r.get("selected_tools")))
        miss_d = sorted(set(t_doms) - p_doms)
        miss_w = [w for w in w_tools if w not in s_tools]
        miss_w_in_dom = [w for w in miss_w if _tool_domain_from_id(w) in p_doms]
        miss_w_dom = [w for w in miss_w if _tool_domain_from_id(w) not in p_doms]
        missing_doms_col.append(miss_d)
        missing_writes_col.append(miss_w)
        missing_writes_in_sel_dom_col.append(miss_w_in_dom)
        missing_writes_due_to_dom_col.append(miss_w_dom)

    df["missing_domains"] = missing_doms_col
    df["missing_write_tools"] = missing_writes_col
    df["missing_write_tools_in_selected_domain"] = missing_writes_in_sel_dom_col
    df["missing_write_tools_due_to_domain"] = missing_writes_due_to_dom_col

    total_tasks = len(df)
    infra_mask = _infra_mask(df)
    n_infra = int(infra_mask.sum())
    ev = df[~infra_mask]
    n_evaluated = len(ev)
    n_success = int(ev["success"].astype(bool).sum()) if n_evaluated else 0
    n_failed_eval = n_evaluated - n_success
    failed_df = df[df["failure_category"] != "success"].copy()
    n_failed_total = len(failed_df)

    # Category counts across all tasks
    vc_all = df["failure_category"].value_counts()
    categories_all = []
    for cat, count in vc_all.items():
        is_fail = cat != "success"
        categories_all.append({
            "category": cat,
            "stage": failure_stage(cat),
            "count": int(count),
            "pct_all_tasks": float(count / total_tasks * 100.0) if total_tasks else 0.0,
            "pct_failed_tasks": (float(count / n_failed_total * 100.0) if (is_fail and n_failed_total) else 0.0),
        })

    # Breakdown by n_domains across all tasks
    by_n_domains = []
    if "n_domains" in df.columns:
        for nd, g in df.groupby("n_domains"):
            g_ev = g[~_infra_mask(g)]
            g_succ = int(g_ev["success"].astype(bool).sum()) if len(g_ev) else 0
            g_fail = len(g) - g_succ
            cats = {k: int(v) for k, v in g["failure_category"].value_counts().items() if k != "success"}
            by_n_domains.append({
                "n_domains": int(nd),
                "total_tasks": int(len(g)),
                "evaluated_tasks": int(len(g_ev)),
                "n_success": g_succ,
                "n_failed_including_infra": g_fail,
                "success_rate_evaluated": float(g_succ / len(g_ev)) if len(g_ev) else None,
                "success_rate_all_tasks": float(g_succ / len(g)) if len(g) else None,
                "mean_latency_s": float(pd.to_numeric(g["latency"], errors="coerce").mean()) if "latency" in g else None,
                "failure_categories": cats,
            })

    # Breakdown by true domain (a multi-domain task contributes to each of its true domains)
    by_true_domain = []
    if "true_domains" in df.columns:
        dom_rows = []
        for idx, r in df.iterrows():
            for d in _as_list(r.get("true_domains")):
                dom_rows.append((d, idx))
        if dom_rows:
            dom_map = {}
            for d, idx in dom_rows:
                dom_map.setdefault(d, []).append(idx)
            for d in sorted(dom_map):
                g = df.loc[dom_map[d]]
                g_ev = g[~_infra_mask(g)]
                g_succ = int(g_ev["success"].astype(bool).sum()) if len(g_ev) else 0
                cats = {k: int(v) for k, v in g["failure_category"].value_counts().items() if k != "success"}
                by_true_domain.append({
                    "domain": d,
                    "total_tasks": int(len(g)),
                    "n_success": g_succ,
                    "n_failed_including_infra": int(len(g) - g_succ),
                    "success_rate_evaluated": float(g_succ / len(g_ev)) if len(g_ev) else None,
                    "failure_categories": cats,
                })

    # Breakdown by base_template across all tasks
    by_template = []
    if "base_template" in df.columns:
        for tpl, g in df.groupby("base_template"):
            g_ev = g[~_infra_mask(g)]
            g_succ = int(g_ev["success"].astype(bool).sum()) if len(g_ev) else 0
            g_fail = len(g) - g_succ
            cats = {k: int(v) for k, v in g["failure_category"].value_counts().items() if k != "success"}
            dominant = max(cats.items(), key=lambda kv: kv[1])[0] if cats else "none"
            by_template.append({
                "base_template": str(tpl),
                "n_domains": int(g["n_domains"].iloc[0]) if "n_domains" in g else None,
                "true_domains": _as_list(g["true_domains"].iloc[0]) if "true_domains" in g else [],
                "total_tasks": int(len(g)),
                "n_success": g_succ,
                "n_failed_including_infra": g_fail,
                "success_rate_all_tasks": float(g_succ / len(g)) if len(g) else 0.0,
                "mean_latency_s": float(pd.to_numeric(g["latency"], errors="coerce").mean()) if "latency" in g else None,
                "dominant_failure_category": dominant,
                "failure_categories": cats,
            })
        by_template.sort(key=lambda x: (-x["n_failed_including_infra"], x["success_rate_all_tasks"], x["base_template"]))

    # Side effects & agent_error summaries on failed tasks
    side_effects_failed = int(failed_df["side_effects"].astype(bool).sum()) if ("side_effects" in failed_df and not failed_df.empty) else 0
    agent_errors = {}
    if "agent_error" in failed_df.columns and not failed_df.empty:
        ae = failed_df["agent_error"].dropna().astype(str).str.strip()
        ae = ae[ae != ""]
        agent_errors = {str(k): int(v) for k, v in ae.value_counts().head(20).items()}

    flags_all = {}
    flags_failed = {}
    if "flags" in df.columns:
        fa = df["flags"].apply(_as_list).explode().dropna()
        flags_all = {str(k): int(v) for k, v in fa.value_counts().items() if str(k).strip()}
        ff = failed_df["flags"].apply(_as_list).explode().dropna() if not failed_df.empty else pd.Series(dtype=str)
        flags_failed = {str(k): int(v) for k, v in ff.value_counts().items() if str(k).strip()}

    summary = {
        "total_tasks": total_tasks,
        "evaluated_tasks": n_evaluated,
        "infra_error_tasks": n_infra,
        "n_success": n_success,
        "n_failed_evaluated": n_failed_eval,
        "n_failed_including_infra": n_failed_total,
        "categories_all_tasks": categories_all,
        "by_n_domains": by_n_domains,
        "by_true_domain": by_true_domain,
        "by_template": by_template,
        "side_effects_in_failed": side_effects_failed,
        "agent_errors_in_failed": agent_errors,
        "selector_flags_all": flags_all,
        "selector_flags_in_failed": flags_failed,
    }

    fail_cols = [c for c in [
        "config_id", "task_idx", "base_template", "n_domains", "true_domains", "pred_domains",
        "missing_domains", "write_tools", "selected_tools", "missing_write_tools",
        "missing_write_tools_in_selected_domain", "missing_write_tools_due_to_domain",
        "failure_category", "failure_stage", "complete_domain", "complete_write",
        "side_effects", "agent_error", "infra_error", "latency", "retrieval_latency",
        "agent_latency", "n_tools", "total_tokens", "flags", "query", "final_response",
    ] if c in failed_df.columns]
    return summary, df, failed_df[fail_cols].reset_index(drop=True)


def compute_test_metrics(logs: pd.DataFrame, B: int = 2000) -> dict:
    """Compute structured metrics for the entire test set:
    1. Task success rate across the entire test set (evaluated & all tasks, plus breakdowns).
    2. Average latency across the entire test set (total, retrieval, agent + distribution stats).
    3. Failure analysis across all tasks.
    """
    failure_summary, df, failed_df = build_failure_analysis(logs)
    infra_mask = _infra_mask(df)
    ev = df[~infra_mask].reset_index(drop=True)

    # 1. Task Success Rate
    sr_mean, sr_lo, sr_hi, sr_n = mean_ci(ev.assign(success=ev["success"].astype(float)), "success", B) if not ev.empty else (np.nan, np.nan, np.nan, 0)
    n_success = int(ev["success"].astype(bool).sum()) if not ev.empty else 0
    total_tasks = len(df)

    by_group = {}
    if "n_domains" in ev.columns and not ev.empty:
        ev_grp = ev.assign(group=np.where(ev["n_domains"] == 1, "single-domain", "multi-domain"))
        for gname, gd in ev_grp.groupby("group"):
            gm, glo, ghi, gn = mean_ci(gd.assign(success=gd["success"].astype(float)), "success", B)
            by_group[gname] = {
                "n": int(gn),
                "n_success": int(gd["success"].astype(bool).sum()),
                "mean": float(gm),
                "ci_95_low": float(glo),
                "ci_95_high": float(ghi),
            }

    writes_only = None
    if "write_tools" in ev.columns and not ev.empty:
        wmask = ev["write_tools"].apply(lambda x: len(_as_list(x)) > 0)
        if wmask.any():
            wd = ev[wmask]
            wm, wlo, whi, wn = mean_ci(wd.assign(success=wd["success"].astype(float)), "success", B)
            writes_only = {
                "n": int(wn),
                "n_success": int(wd["success"].astype(bool).sum()),
                "mean": float(wm),
                "ci_95_low": float(wlo),
                "ci_95_high": float(whi),
            }

    # 2. Average Latency across entire test set (and evaluated subset if infra errors exist)
    lat_all = {
        "total_latency_s": latency_summary(df, "latency", B),
        "retrieval_latency_s": latency_summary(df, "retrieval_latency", B),
        "agent_latency_s": latency_summary(df, "agent_latency", B),
    }
    lat_eval = (
        {
            "total_latency_s": latency_summary(ev, "latency", B),
            "retrieval_latency_s": latency_summary(ev, "retrieval_latency", B),
            "agent_latency_s": latency_summary(ev, "agent_latency", B),
        }
        if failure_summary["infra_error_tasks"] > 0
        else lat_all
    )

    return {
        "total_tasks": total_tasks,
        "evaluated_tasks": len(ev),
        "infra_error_tasks": failure_summary["infra_error_tasks"],
        "n_templates": int(df["base_template"].nunique()) if "base_template" in df.columns else None,
        "task_success_rate": {
            "evaluated": {
                "mean": float(sr_mean) if not np.isnan(sr_mean) else None,
                "ci_95_low": float(sr_lo) if not np.isnan(sr_lo) else None,
                "ci_95_high": float(sr_hi) if not np.isnan(sr_hi) else None,
                "n_success": n_success,
                "n_failed": len(ev) - n_success,
                "n": int(sr_n),
            },
            "all_tasks": {
                "rate": float(n_success / total_tasks) if total_tasks else None,
                "n_success": n_success,
                "n_not_success": total_tasks - n_success,
                "n": total_tasks,
            },
            "by_domain_group": by_group,
            "writes_only": writes_only,
        },
        "latency_all_tasks": lat_all,
        "latency_evaluated_tasks": lat_eval,
        "failure_analysis": failure_summary,
        "failed_task_count": len(failed_df),
    }


def _fmt_lat_row(label: str, stats: dict | None) -> str:
    if not stats:
        return f"| {label} | n/a | n/a | n/a | n/a | n/a | n/a | 0 |"
    return (
        f"| {label} | {stats['mean_s']:.4f} [{stats['ci_95_low_s']:.4f}, {stats['ci_95_high_s']:.4f}] "
        f"| {stats['std_s']:.4f} | {stats['median_s']:.4f} | {stats['p95_s']:.4f} "
        f"| {stats['min_s']:.4f} | {stats['max_s']:.4f} | {stats['n']} |"
    )


def analyse(logs: pd.DataFrame, B: int = 2000) -> tuple[str, pd.DataFrame]:
    metrics = compute_test_metrics(logs, B=B)
    fail_sum, df, failed_df = build_failure_analysis(logs)
    n_infra = fail_sum["infra_error_tasks"]
    ev = df[~_infra_mask(df)].reset_index(drop=True)

    sr_ev = metrics["task_success_rate"]["evaluated"]
    sr_all = metrics["task_success_rate"]["all_tasks"]
    lat_all = metrics["latency_all_tasks"]

    out = [
        f"# Held-out results\n\nTasks: {len(df)}; templates: {df.base_template.nunique()}; "
        f"excluded from outcome metrics due to infra errors: {n_infra}.\n",
        "## Test Set Summary (Task Success Rate & Latency)\n",
        "| Summary Metric | Value |",
        "|---|---|",
        f"| Task success rate (evaluated test set) | "
        f"{fmt(sr_ev['mean'] if sr_ev['mean'] is not None else np.nan, sr_ev['ci_95_low'] if sr_ev['ci_95_low'] is not None else np.nan, sr_ev['ci_95_high'] if sr_ev['ci_95_high'] is not None else np.nan, sr_ev['n'], True)} "
        f"({sr_ev['n_success']}/{sr_ev['n']} succeeded, {sr_ev['n_failed']} failed) |",
        f"| Task success rate (all test tasks incl. infra) | "
        f"{(sr_all['rate']*100):.1f}% ({sr_all['n_success']}/{sr_all['n']}) |" if sr_all["rate"] is not None else "| Task success rate (all test tasks incl. infra) | n/a |",
    ]
    if lat_all["total_latency_s"]:
        tl = lat_all["total_latency_s"]
        out.append(f"| Mean total latency (all test tasks) | {tl['mean_s']:.4f}s [{tl['ci_95_low_s']:.4f}, {tl['ci_95_high_s']:.4f}] (median {tl['median_s']:.4f}s, p95 {tl['p95_s']:.4f}s, n={tl['n']}) |")
    if lat_all["retrieval_latency_s"]:
        rl = lat_all["retrieval_latency_s"]
        out.append(f"| Mean retrieval latency (all test tasks) | {rl['mean_s']:.6f}s [{rl['ci_95_low_s']:.6f}, {rl['ci_95_high_s']:.6f}] (n={rl['n']}) |")
    if lat_all["agent_latency_s"]:
        al = lat_all["agent_latency_s"]
        out.append(f"| Mean agent latency (all test tasks) | {al['mean_s']:.4f}s [{al['ci_95_low_s']:.4f}, {al['ci_95_high_s']:.4f}] (n={al['n']}) |")

    out += [
        "\n### Latency Breakdown (Entire Test Set)\n",
        "| Latency Component | Mean [95% CI] (s) | Std (s) | Median (s) | P95 (s) | Min (s) | Max (s) | n |",
        "|---|---|---|---|---|---|---|---|",
        _fmt_lat_row("Total end-to-end latency", lat_all["total_latency_s"]),
        _fmt_lat_row("Retrieval latency", lat_all["retrieval_latency_s"]),
        _fmt_lat_row("Agent latency", lat_all["agent_latency_s"]),
        "",
        "## Overall\n",
        metric_table(ev, B),
        "",
    ]

    ev_grp = ev.assign(group=np.where(ev.n_domains == 1, "single-domain", "multi-domain"))
    for g, d in ev_grp.groupby("group"):
        out += [f"\n## {g} (n={len(d)}, templates={d.base_template.nunique()})\n", metric_table(d.reset_index(drop=True), B)]

    wmask = ev["write_tools"].apply(lambda x: len(_as_list(x)) > 0)
    out += [
        f"\n## Tasks with >=1 ground-truth write action (n={int(wmask.sum())}; excludes tasks where doing nothing counts as correct)\n",
        metric_table(ev[wmask].reset_index(drop=True), B),
    ]

    out += ["\n## By number of domains\n", "| #domains | n | success | complete-domain | mean |S(q)| | mean latency (s) |", "|---|---|---|---|---|---|"]
    for k, d in ev.groupby("n_domains"):
        mlat = pd.to_numeric(d["latency"], errors="coerce").mean() if "latency" in d else np.nan
        out.append(f"| {k} | {len(d)} | {d.success.mean()*100:.1f}% | {d.complete_domain.mean()*100:.1f}% | {d.n_tools.mean():.1f} | {mlat:.3f} |")

    # ---------------- hypotheses
    out.append("\n## Hypotheses (association only, no causal claims)\n")
    def h1(d):
        s, m = d[d.n_domains == 1].complete_domain.mean(), d[d.n_domains > 1].complete_domain.mean()
        return s - m
    d1 = h1(ev)
    lo, hi = boot(ev, h1, B)
    out.append(f"**H1** complete-domain coverage, single minus multi-domain: {d1*100:.1f} pp [{lo*100:.1f}, {hi*100:.1f}] "
               f"(single {ev[ev.n_domains==1].complete_domain.mean()*100:.1f}%, multi {ev[ev.n_domains>1].complete_domain.mean()*100:.1f}%). "
               f"Supported if the CI excludes 0 and the difference is positive.")

    w = ev[ev.complete_write.notna()].reset_index(drop=True)
    def h2(d):
        a, b = d[d.complete_write == 1].success, d[d.complete_write == 0].success
        return a.mean() - b.mean() if len(a) and len(b) else np.nan
    n_c, n_i = int((w.complete_write == 1).sum()), int((w.complete_write == 0).sum())
    d2 = h2(w)
    lo, hi = boot(w, h2, B)
    out.append(f"**H2** success, complete minus incomplete write-tool coverage: "
               f"{d2*100:.1f} pp [{lo*100:.1f}, {hi*100:.1f}] (complete n={n_c}, incomplete n={n_i})."
               + (" Incomplete group is very small; interpret with caution." if n_i < 20 else ""))

    rho = _spearman_rho(ev.n_domains, ev.n_tools)
    lo, hi = boot(ev, lambda d: _spearman_rho(d.n_domains, d.n_tools), B)
    out.append(f"**H3** Spearman rho(#domains, |S(q)|) = {rho:.3f} [{lo:.3f}, {hi:.3f}].")

    # ---------------- failure analysis across ALL tasks
    out += [
        "\n## Failure analysis (all tasks)\n",
        f"Total tasks: {fail_sum['total_tasks']} | Succeeded: {fail_sum['n_success']} | "
        f"Failed (evaluated): {fail_sum['n_failed_evaluated']} | Infra errors: {fail_sum['infra_error_tasks']} | "
        f"Total non-success tasks: {fail_sum['n_failed_including_infra']}.\n",
        "### Outcomes & Failure Categories (All Tasks)\n",
        "| Category | Pipeline Stage | n | % of all tasks | % of failed tasks |",
        "|---|---|---|---|---|",
    ]
    for item in fail_sum["categories_all_tasks"]:
        pct_fail = f"{item['pct_failed_tasks']:.1f}%" if item["category"] != "success" else "-"
        out.append(f"| {item['category']} | {item['stage']} | {item['count']} | {item['pct_all_tasks']:.1f}% | {pct_fail} |")

    if fail_sum["by_true_domain"]:
        out += [
            "\n### Failure Breakdown by True Domain\n",
            "| Domain | Tasks | Succeeded | Failed | Success Rate | Failure Categories |",
            "|---|---|---|---|---|---|",
        ]
        for item in fail_sum["by_true_domain"]:
            sr_str = f"{item['success_rate_evaluated']*100:.1f}%" if item["success_rate_evaluated"] is not None else "n/a"
            cats_str = ", ".join(f"{k}={v}" for k, v in sorted(item["failure_categories"].items())) or "none"
            out.append(f"| {item['domain']} | {item['total_tasks']} | {item['n_success']} | {item['n_failed_including_infra']} | {sr_str} | {cats_str} |")

    failing_templates = [t for t in fail_sum["by_template"] if t["n_failed_including_infra"] > 0]
    if failing_templates:
        out += [
            "\n### Failure Breakdown by Base Template (Templates with >=1 Failure)\n",
            "| Template | #domains | Tasks | Failed | Success Rate | Mean Latency (s) | Dominant Failure | Breakdown |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for item in failing_templates:
            cats_str = ", ".join(f"{k}={v}" for k, v in sorted(item["failure_categories"].items()))
            mlat_str = f"{item['mean_latency_s']:.3f}" if item["mean_latency_s"] is not None else "n/a"
            out.append(
                f"| {item['base_template']} | {item['n_domains']} | {item['total_tasks']} | {item['n_failed_including_infra']} "
                f"| {item['success_rate_all_tasks']*100:.1f}% | {mlat_str} | {item['dominant_failure_category']} | {cats_str} |"
            )

    if fail_sum["agent_errors_in_failed"]:
        out += ["\n### Agent Errors Among Failed Tasks\n", "| Agent Error | n |", "|---|---|"]
        for err_msg, cnt in fail_sum["agent_errors_in_failed"].items():
            safe_msg = err_msg.replace("\n", " ").replace("|", "/")[:120]
            out.append(f"| {safe_msg} | {cnt} |")

    out.append(f"\nSide effects observed among failed tasks: {fail_sum['side_effects_in_failed']}/{fail_sum['n_failed_including_infra']}.")
    out.append("\nCategories are descriptive. 'execution_error_or_read_tool_omission' cannot be separated without inspecting traces "
               "(ground truth lists only write actions); sample these manually.")
    if fail_sum["selector_flags_all"]:
        out += ["\nSelector flags (all tasks): " + ", ".join(f"{k}={v}" for k, v in fail_sum["selector_flags_all"].items())]
    if fail_sum["selector_flags_in_failed"]:
        out += ["Selector flags (failed tasks): " + ", ".join(f"{k}={v}" for k, v in fail_sum["selector_flags_in_failed"].items())]
    return "\n".join(out), df
