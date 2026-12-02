"""Validation-only parameter search (Section 3.2.6). Never touches test tasks."""
from __future__ import annotations
import itertools
import numpy as np, pandas as pd
from .selector import Params


def task_row(sel_obj, task, selection):
    S = set(selection.tool_ids)
    dtrue = set(task.domains)
    wr = set(task.write_tools)
    return {
        "n_tools": len(S),
        "def_tokens": sel_obj.definition_tokens(selection.tool_ids),
        "domain_recall": len(dtrue & set(selection.domains)) / len(dtrue),
        "complete_domain": float(dtrue <= set(selection.domains)),
        "write_cov": (len(wr & S) / len(wr)) if wr else np.nan,
        "complete_write": (float(wr <= S)) if wr else np.nan,
    }


def offline_metrics(sel_obj, tasks, A, S, p: Params) -> dict:
    rows = [task_row(sel_obj, t, sel_obj.select(A[i], S[i], p)) for i, t in enumerate(tasks)]
    df = pd.DataFrame(rows)
    out = df.mean(numeric_only=True).to_dict()
    out["token_ratio"] = out["def_tokens"] / sel_obj.full_catalogue_tokens
    return out


def build_grid(sel_obj, A, S, cfg: dict) -> list[Params]:
    """eps from the observed gap distribution, tau from the query-tool score distribution."""
    gaps = (A.max(1, keepdims=True) - A).ravel()
    gaps = gaps[gaps > 0]
    eps = sorted({0.0, *np.quantile(gaps, cfg["epsilon_quantiles"]).round(4).tolist()})
    taus = sorted(set(np.quantile(S.ravel(), cfg["tau_quantiles"]).round(4).tolist()))
    grid = []
    for e, t, lo, hi in itertools.product(eps, taus, cfg["min_k"], cfg["max_k"]):
        try:
            p = Params(float(e), float(t), int(lo), int(hi)); sel_obj.check(p); grid.append(p)
        except ValueError:
            continue
    return grid, {"epsilon_candidates": eps, "tau_candidates": taus,
                  "score_quantiles_used": {"eps": cfg["epsilon_quantiles"], "tau": cfg["tau_quantiles"]}}


def run_grid(sel_obj, tasks, A, S, grid) -> pd.DataFrame:
    rows = []
    for p in grid:
        m = offline_metrics(sel_obj, tasks, A, S, p)
        rows.append({**p.asdict(), **m})
    return pd.DataFrame(rows)


def pareto_front(df: pd.DataFrame) -> pd.DataFrame:
    """Non-dominated on (maximise write_cov, maximise complete_domain, minimise def_tokens)."""
    keep = []
    v = df[["write_cov", "complete_domain", "def_tokens"]].to_numpy()
    for i, a in enumerate(v):
        dom = any((b[0] >= a[0] and b[1] >= a[1] and b[2] <= a[2]) and (b[0] > a[0] or b[1] > a[1] or b[2] < a[2])
                  for j, b in enumerate(v) if j != i)
        keep.append(not dom)
    return df[keep]


def shortlist(grid_df: pd.DataFrame, n: int, tol: float = 0.10) -> pd.DataFrame:
    """Pareto front on (write_cov, complete_domain, def_tokens); keep points within `tol` (default 10 pp) of the best
    write-tool coverage (a floor, so cheap-but-useless configs are excluded), then spread n picks evenly from cheapest to most generous (token axis).
    Rationale: the agent stage must compare different prompt-size/coverage trade-offs, not n near-identical configs."""
    pf = pareto_front(grid_df).drop_duplicates(subset=["write_cov", "complete_domain", "def_tokens"])
    cand = pf[pf["write_cov"] >= pf["write_cov"].max() - tol].sort_values("def_tokens")
    if len(cand) <= n: return cand
    idx = sorted(set(np.linspace(0, len(cand) - 1, n).round().astype(int)))
    return cand.iloc[idx]


def edge_warnings(sl: pd.DataFrame, meta: dict, cfg: dict) -> list[str]:
    """A winner at the edge of the grid means the grid may be too narrow."""
    w = []
    eps, tau = meta["epsilon_candidates"], meta["tau_candidates"]
    if (sl.epsilon >= max(eps) - 1e-9).any(): w.append("some shortlisted configs use the LARGEST epsilon in the grid -> consider larger epsilon candidates")
    if (sl.tau <= min(tau) + 1e-9).any(): w.append("some shortlisted configs use the SMALLEST tau in the grid -> consider smaller tau candidates")
    if (sl.tau >= max(tau) - 1e-9).any(): w.append("some shortlisted configs use the LARGEST tau in the grid")
    if (sl.max_k >= max(cfg["max_k"])).any() and max(cfg["max_k"]) < 27: w.append("max_k at grid edge")
    return w


def choose_final(val_runs: pd.DataFrame, success_tolerance_pp: float) -> pd.DataFrame:
    """Select lowest token use while success remains close to the best shortlist config.

    The reference is the BEST success among shortlisted configs on validation,
    not a separate baseline. `success_tolerance_pp` must be declared pre-test.
    """
    if not (0 <= success_tolerance_pp <= 100):
        raise ValueError("success_tolerance_pp must be between 0 and 100")
    if val_runs.empty:
        raise ValueError("No valid validation runs available")
    agg = val_runs.groupby("config_id").agg(
        success=("success", "mean"), tokens=("total_tokens", "mean"),
        agent_latency=("latency", "mean"),
        retrieval_latency=("retrieval_latency", "mean"),
        n_tasks=("task_idx", "nunique"),
        n_with_tokens=("total_tokens", "count"),
        n_with_latency=("latency", "count"),
    ).reset_index()
    # run_tasks already records latency = retrieval_latency + agent_latency.
    agg["total_latency"] = agg["agent_latency"]
    agg["success_gap_pp"] = 100 * (agg.success.max() - agg.success)
    agg["eligible"] = ((agg.success_gap_pp <= success_tolerance_pp + 1e-9)
                       & (agg.n_with_tokens == agg.n_tasks)
                       & (agg.n_with_latency == agg.n_tasks))
    if not agg.eligible.any():
        raise ValueError("No config meets success tolerance with complete API token usage")
    # Eligible candidates rank first, then by total tokens, then success, then latency.
    return agg.sort_values(["eligible", "tokens", "success", "total_latency"],
                           ascending=[False, True, False, True], na_position="last").reset_index(drop=True)
