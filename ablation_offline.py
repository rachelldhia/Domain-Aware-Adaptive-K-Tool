"""Offline ablation on VALIDATION tasks only. Never inspect held-out test outcomes.

Use this for diagnostic coverage/token comparisons before freezing the main
method. This does NOT test LLM success or prove causal improvements.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from adak.split import apply_split
from adak.selector import Params
from adak import tune as T
from run_experiment import load, assert_run_unchanged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='runs/exp2')
    parser.add_argument('--mock', action='store_true')
    parser.add_argument('--B', type=int, default=1000)
    args = parser.parse_args()

    cfg = json.load(open('config.json'))
    tools, tasks, enc, selector = load(cfg, args.mock)
    assert_run_unchanged(args.out, cfg, args.mock, tools)
    split = json.load(open(os.path.join(args.out, 'split.json')))
    val, _ = apply_split(tasks, split)  # IMPORTANT: never use the test set here
    A, S = selector.score([t.query for t in val])
    n_shared, n_all = len(selector.shared), len(tools)
    full_grid, _ = T.build_grid(selector, A, S, cfg['grid'])
    models = {
        'domain_aware_adaptive_k': full_grid,
        'adaptive_without_domain_gate': sorted(
            {Params(10.0, p.tau, p.min_k, p.max_k) for p in full_grid},
            key=lambda p: (p.tau, p.min_k, p.max_k)),
        'domain_only': sorted(
            {Params(p.epsilon, -2.0, n_shared, n_all) for p in full_grid},
            key=lambda p: p.epsilon),
        'fixed_k_reference': [Params(10.0, -2.0, k, k) for k in range(max(n_shared, 2), n_all + 1)],
    }
    tables = {
        method: pd.DataFrame([{**p.asdict(), **T.offline_metrics(selector, val, A, S, p)} for p in params])
        for method, params in models.items()
    }
    rows = []
    for token_budget in (0.5, 0.6, 0.7, 0.8, 0.9):
        for method, scores in tables.items():
            candidates = scores[scores.token_ratio <= token_budget]
            if candidates.empty:
                rows.append({'budget': token_budget, 'method': method, 'note': 'no candidate under token budget'})
                continue
            best = candidates.sort_values(['write_cov', 'complete_domain', 'def_tokens'],
                                          ascending=[False, False, True]).iloc[0]
            rows.append({'budget': token_budget, 'method': method,
                         'epsilon': round(float(best.epsilon), 4),
                         'tau': round(float(best.tau), 4),
                         'min_k': int(best.min_k), 'max_k': int(best.max_k),
                         'validation_token_ratio': round(float(best.token_ratio), 4),
                         'validation_write_cov': round(float(best.write_cov), 4),
                         'validation_complete_domain': round(float(best.complete_domain), 4),
                         'validation_mean_tools': round(float(best.n_tools), 2)})
    result = pd.DataFrame(rows)
    outfile = os.path.join(args.out, 'ablation_offline_validation.csv')
    result.to_csv(outfile, index=False)
    print(('*** MOCK, synthetic data; NOT research results ***\n' if args.mock else '')
          + result.to_string(index=False))
    print('\nOffline validation-only estimates. No test labels inspected, no agent executed.')
    print(f'Wrote {outfile}')


if __name__ == '__main__':
    main()
