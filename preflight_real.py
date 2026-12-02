#!/usr/bin/env python3
"""API-free, reproducible verification of the real WorkBench adapter.

Run before prepare. This is a compatibility check, not a real-agent validation.
It does not call a paid LLM or inspect held-out task outcomes for optimization.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path


def preflight(config):
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    repo = Path(cfg["workbench_repo"])
    errors = []
    if not (repo / "src" / "evals" / "agent.py").is_file():
        errors.append("WorkBench source missing. Clone the pinned commit into WorkBench/")
    if not (repo / "data" / "processed" / "tasks_and_outcomes").is_dir():
        errors.append("WorkBench task/outcome CSV directory missing")
    for pkg in ("tiktoken", "sentence_transformers", "openai", "numpy", "pandas", "scipy", "dotenv"):
        if importlib.util.find_spec(pkg) is None:
            errors.append(f"Python dependency missing: {pkg}")
    if errors:
        return errors
    try:
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if not head.startswith(str(cfg["workbench_commit"])):
            errors.append(f"WorkBench commit {head[:12]} differs from pinned {cfg['workbench_commit']}")
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True)
        if dirty.strip():
            errors.append("WorkBench tracked source/data files have uncommitted modifications")
    except (OSError, subprocess.CalledProcessError) as exc:
        errors.append(f"Unable to verify WorkBench git revision: {exc}")
    try:
        from adak.data import load_workbench_tools, load_workbench_tasks
        tools = load_workbench_tools(str(repo), cfg["tool_text"]["split_name"])
        tasks = load_workbench_tasks(str(repo))
        from src.evals.inference import _run_single_task
        from src.evals.agent import MODEL_REGISTRY
        from src.evals.evaluation import is_correct, has_side_effects
        if len(tools) != 27 or len([t for t in tools if t.domain is None]) != 1:
            errors.append("Expected 27 tools total, with exactly one shared tool")
        if len(tasks) != 690 or len({t.base_template for t in tasks}) != 69:
            errors.append("Expected 690 tasks and 69 unique base templates")
        if len({t.id for t in tools}) != len(tools):
            errors.append("Duplicate tool IDs")
        if cfg["agent"]["model"] not in MODEL_REGISTRY:
            errors.append(f"Model {cfg['agent']['model']} missing from WorkBench MODEL_REGISTRY")
        if any(not t.query.strip() for t in tasks):
            errors.append("Empty task queries")
        if {w for t in tasks for w in t.write_tools} - {t.id for t in tools}:
            errors.append("Ground-truth write action references unknown tool")
        import inspect
        if len(inspect.signature(_run_single_task).parameters) < 4:
            errors.append("Incompatible WorkBench _run_single_task function")
        if len(inspect.signature(is_correct).parameters) != 3 or len(inspect.signature(has_side_effects).parameters) != 2:
            errors.append("Incompatible WorkBench evaluation signatures")
    except Exception as exc:
        errors.append(f"WorkBench import/adapter failure: {type(exc).__name__}: {exc}")
    return errors


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    args = ap.parse_args()
    faults = preflight(args.config)
    if faults:
        print("REAL PREFLIGHT FAILED (no LLM calls were made):")
        for f in faults:
            print("  -", f)
        sys.exit(1)
    print("REAL PREFLIGHT PASSED: pinned WorkBench, tool/task loading and evaluator imports")
    print("This DOES NOT prove actual LLM calls, task success, or scientific validity.")
