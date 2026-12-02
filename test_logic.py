"""Small, dependency-light regression suite. Run `python test_logic.py`."""
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from adak import data as D
from adak.agent import MockAgent, classify_agent_error
from adak.encoders import HashingEncoder
from adak.selector import DomainAwareAdaptiveK, Params
from adak.tune import choose_final
from adak.evaluate import analyse, build_failure_analysis, compute_test_metrics, failure_category
from evaluate_test_set import evaluate_logs
from run_experiment import assert_run_unchanged, run_tasks, write_manifest, validate_full_coverage


def test_selector():
    tools = D.mock_tools()
    tasks = D.mock_tasks(0)[::5]
    selector = DomainAwareAdaptiveK(tools, HashingEncoder())
    A, S = selector.score([task.query for task in tasks])
    shared = {t.id for t in selector.shared}
    order = {t.id: i for i, t in enumerate(tools)}
    checks = 0
    for eps, tau, minimum, maximum in itertools.product(
        [0.0, 0.2, 10.0], [-2.0, 0.05, 2.0], [1, 2, 4, 6], [4, 8, 16, 27]
    ):
        if minimum > maximum:
            continue
        params = Params(eps, tau, minimum, maximum)
        for i in range(len(tasks)):
            result = selector.select(A[i], S[i], params)
            chosen = result.tool_ids
            assert minimum <= len(chosen) <= maximum, (params, chosen)
            assert len(chosen) == len(set(chosen)), 'duplicate tools'
            assert shared <= set(chosen), 'shared tool missing'
            assert chosen == sorted(chosen, key=order.get), 'catalogue order changed'
            assert result.pool_size >= minimum, 'fallback failed to expand candidate domains'
            assert all(t.domain in result.domains for t in tools if t.id in chosen and t.domain is not None)
            assert selector.select(A[i], S[i], params).tool_ids == chosen
            checks += 1
    # Deterministically force a small pool, verifying the actual fallback.
    local_a = np.full(len(selector.domains), -1.0)
    local_a[selector.domains.index('customer_relationship_manager')] = 1.0
    local_s = S[0]
    result = selector.select(local_a, local_s, Params(0.0, 2.0, 6, 8))
    assert len(result.tool_ids) >= 6 and 'expanded_domains_for_min_k' in result.flags
    checks += 1
    for invalid in [Params(0.1, 0.1, 0, 5), Params(0.1, 0.1, 5, 4), Params(0.1, 0.1, 2, 28),
                    Params(-0.1, 0.1, 2, 4), Params(float('nan'), 0.1, 2, 4),
                    Params(0.1, float('inf'), 2, 4)]:
        try:
            selector.select(A[0], S[0], invalid)
            raise AssertionError('invalid params accepted')
        except ValueError:
            checks += 1
    for score in (np.full(len(selector.domains), np.nan), np.ones(len(selector.domains) + 1)):
        try:
            selector.select(score, S[0], Params(0.1, 0.1, 2, 4))
            raise AssertionError("invalid shape/NaN accepted")
        except ValueError:
            checks += 1
    return checks, selector, tasks, tools


def test_error_classification():
    stopped = 'AGENT_STOPPED'
    assert classify_agent_error(stopped, stopped) == (stopped, None)
    assert classify_agent_error('Context window exceeded', stopped) == ('Context window exceeded', None)
    assert classify_agent_error('unexpected tool arguments', stopped) == ('unexpected tool arguments', None)
    assert classify_agent_error('empty_llm_response', stopped) == ('empty_llm_response', None)
    assert classify_agent_error('HTTP 429 RateLimitError', stopped)[1]
    assert classify_agent_error('APIConnectionError: network failure', stopped)[1]
    assert classify_agent_error('', stopped) == (None, None)
    # pandas read_json produces NaN for null error fields: NaN must not be truthy.
    clean = {'infra_error': np.nan, 'success': True, 'complete_domain': True,
             'write_tool_omitted_in_selected_domain': False}
    assert failure_category(clean) == 'success'
    assert failure_category({**clean, 'success': False}) == 'execution_error_or_read_tool_omission'
    return 9


def test_tuning():
    df = pd.DataFrame([
        {'config_id': 'c0', 'task_idx': 0, 'success': True, 'total_tokens': 220, 'latency': 2, 'retrieval_latency': 0.2},
        {'config_id': 'c0', 'task_idx': 1, 'success': True, 'total_tokens': 200, 'latency': 2, 'retrieval_latency': 0.2},
        {'config_id': 'c1', 'task_idx': 0, 'success': True, 'total_tokens': 100, 'latency': 1, 'retrieval_latency': 0.1},
        {'config_id': 'c1', 'task_idx': 1, 'success': True, 'total_tokens': 120, 'latency': 1, 'retrieval_latency': 0.1},
        {'config_id': 'c2', 'task_idx': 0, 'success': False, 'total_tokens': 30, 'latency': 1, 'retrieval_latency': 0.1},
        {'config_id': 'c2', 'task_idx': 1, 'success': False, 'total_tokens': 20, 'latency': 1, 'retrieval_latency': 0.1},
    ])
    ranking = choose_final(df, success_tolerance_pp=2.0)
    assert ranking.iloc[0].config_id == 'c1' and bool(ranking.iloc[0].eligible)
    assert not bool(ranking[ranking.config_id == 'c2'].iloc[0].eligible)
    # latency already includes retrieval, so do not count it twice.
    assert np.isclose(ranking[ranking.config_id == 'c1'].iloc[0].total_latency, 1.0)
    missing = df.copy()
    missing.loc[missing.config_id == 'c1', 'total_tokens'] = np.nan
    ranking_missing = choose_final(missing, success_tolerance_pp=2.0)
    assert not bool(ranking_missing[ranking_missing.config_id == 'c1'].iloc[0].eligible)
    return 4


def test_latency_and_manifest(selector, tasks, tools):
    cfg = {'seed': 42, 'workbench_commit': 'none', 'agent': {'model': 'mock'},
           'encoder': {'type': 'hashing'}, 'tool_text': {'split_name': True}}
    with tempfile.TemporaryDirectory() as out:
        out = Path(out)
        manifest = out / 'manifest.json'
        write_manifest(cfg, tools, tasks, selector.encoder, True, str(manifest))
        assert_run_unchanged(str(out), cfg, True, tools)
        try:
            assert_run_unchanged(str(out), {**cfg, 'agent': {'model': 'other'}}, True, tools)
            raise AssertionError('changed model was accepted')
        except SystemExit:
            pass
        rows = run_tasks(selector, MockAgent(seed=42), tasks[:2], Params(0.0, 0.5, 6, 8),
                         {t.id: t for t in tools}, config_id='unit')
        assert len(rows) == 2
        assert all(r['latency'] >= r['agent_latency'] for r in rows)
        assert all(np.isclose(r['latency'], r['agent_latency'] + r['retrieval_latency']) for r in rows)
        validate_full_coverage(rows, tasks[:2], mock=True, stage='unit-mock')
        rows_nan = [{**r, 'infra_error': np.nan} for r in rows]
        validate_full_coverage(rows_nan, tasks[:2], mock=True, stage='unit-json-roundtrip')
        bad_cases = [
            (rows[:1], 'missing task'),
            ([rows[0], rows[0]], 'duplicate task'),
            ([{**rows[0], 'infra_error': 'HTTP 429'}, rows[1]], 'infra error'),
            ([{**rows[0], 'latency': np.nan}, rows[1]], 'non-finite latency'),
            ([{**rows[0], 'total_tokens': None, 'llm_calls': 1},
              {**rows[1], 'llm_calls': 1}], 'missing usage'),
            ([{**rows[0], 'total_tokens': np.nan, 'llm_calls': 1},
              {**rows[1], 'llm_calls': 1}], 'NaN usage'),
        ]
        for failing_rows, label in bad_cases:
            try:
                validate_full_coverage(failing_rows, tasks[:2], mock=label not in ('missing usage', 'NaN usage'), stage=label)
                raise AssertionError(f'{label}: invalid data accepted')
            except RuntimeError:
                pass
        return 12


def test_evaluation_metrics_and_failure_analysis():
    rows = [
        # 1. Success (single-domain)
        {
            'config_id': 'c0', 'task_idx': 1, 'query': 'Send email', 'base_template': 'T1',
            'n_domains': 1, 'true_domains': ['email'], 'pred_domains': ['email'],
            'write_tools': ['email_send_email'], 'selected_tools': ['email_send_email'],
            'flags': [], 'write_tool_omitted_in_selected_domain': False,
            'domain_recall': 1.0, 'complete_domain': 1.0, 'write_cov': 1.0, 'complete_write': 1.0,
            'n_tools': 2, 'def_tokens': 200, 'token_ratio': 0.1,
            'input_tokens': 500, 'output_tokens': 50, 'total_tokens': 550,
            'retrieval_latency': 0.1, 'latency': 1.1, 'steps': 2,
            'success': True, 'side_effects': False, 'infra_error': None, 'agent_error': None,
        },
        # 2. Domain omission (multi-domain)
        {
            'config_id': 'c0', 'task_idx': 2, 'query': 'Email and calendar', 'base_template': 'T2',
            'n_domains': 2, 'true_domains': ['email', 'calendar'], 'pred_domains': ['email'],
            'write_tools': ['email_send_email', 'calendar_create_event'], 'selected_tools': ['email_send_email'],
            'flags': [], 'write_tool_omitted_in_selected_domain': False,
            'domain_recall': 0.5, 'complete_domain': 0.0, 'write_cov': 0.5, 'complete_write': 0.0,
            'n_tools': 2, 'def_tokens': 200, 'token_ratio': 0.1,
            'input_tokens': 500, 'output_tokens': 50, 'total_tokens': 550,
            'retrieval_latency': 0.2, 'latency': 2.2, 'steps': 2,
            'success': False, 'side_effects': False, 'infra_error': '', 'agent_error': None,
        },
        # 3. Tool omission in selected domain
        {
            'config_id': 'c0', 'task_idx': 3, 'query': 'Create event', 'base_template': 'T3',
            'n_domains': 1, 'true_domains': ['calendar'], 'pred_domains': ['calendar'],
            'write_tools': ['calendar_create_event'], 'selected_tools': ['calendar_search_events'],
            'flags': ['truncated_to_max_k'], 'write_tool_omitted_in_selected_domain': True,
            'domain_recall': 1.0, 'complete_domain': 1.0, 'write_cov': 0.0, 'complete_write': 0.0,
            'n_tools': 2, 'def_tokens': 200, 'token_ratio': 0.1,
            'input_tokens': 500, 'output_tokens': 50, 'total_tokens': 550,
            'retrieval_latency': 0.3, 'latency': 3.3, 'steps': 2,
            'success': False, 'side_effects': False, 'infra_error': np.nan, 'agent_error': None,
        },
        # 4. Execution error or read-tool omission
        {
            'config_id': 'c0', 'task_idx': 4, 'query': 'Reply email', 'base_template': 'T4',
            'n_domains': 1, 'true_domains': ['email'], 'pred_domains': ['email'],
            'write_tools': ['email_reply_email'], 'selected_tools': ['email_reply_email'],
            'flags': [], 'write_tool_omitted_in_selected_domain': False,
            'domain_recall': 1.0, 'complete_domain': 1.0, 'write_cov': 1.0, 'complete_write': 1.0,
            'n_tools': 2, 'def_tokens': 200, 'token_ratio': 0.1,
            'input_tokens': 500, 'output_tokens': 50, 'total_tokens': 550,
            'retrieval_latency': 0.4, 'latency': 4.4, 'steps': 3,
            'success': False, 'side_effects': True, 'infra_error': None, 'agent_error': 'AGENT_STOPPED',
        },
        # 5. Domain + tool omission
        {
            'config_id': 'c0', 'task_idx': 5, 'query': 'CRM and task', 'base_template': 'T5',
            'n_domains': 2, 'true_domains': ['customer_relationship_manager', 'project_management'],
            'pred_domains': ['customer_relationship_manager'],
            'write_tools': ['customer_relationship_manager_add_customer', 'project_management_create_task'],
            'selected_tools': ['customer_relationship_manager_search_customers'],
            'flags': [], 'write_tool_omitted_in_selected_domain': True,
            'domain_recall': 0.5, 'complete_domain': 0.0, 'write_cov': 0.0, 'complete_write': 0.0,
            'n_tools': 2, 'def_tokens': 200, 'token_ratio': 0.1,
            'input_tokens': 500, 'output_tokens': 50, 'total_tokens': 550,
            'retrieval_latency': 0.5, 'latency': 5.5, 'steps': 2,
            'success': False, 'side_effects': False, 'infra_error': None, 'agent_error': None,
        },
    ]
    df = pd.DataFrame(rows)
    metrics = compute_test_metrics(df, B=100)
    assert metrics['total_tasks'] == 5
    assert metrics['evaluated_tasks'] == 5
    assert metrics['infra_error_tasks'] == 0
    assert np.isclose(metrics['task_success_rate']['evaluated']['mean'], 0.2)
    assert np.isclose(metrics['task_success_rate']['all_tasks']['rate'], 0.2)
    assert np.isclose(metrics['latency_all_tasks']['total_latency_s']['mean_s'], 3.3)
    assert np.isclose(metrics['latency_all_tasks']['retrieval_latency_s']['mean_s'], 0.3)
    assert np.isclose(metrics['latency_all_tasks']['agent_latency_s']['mean_s'], 3.0)

    fail_sum, all_df, failed_df = build_failure_analysis(df)
    assert fail_sum['n_success'] == 1 and fail_sum['n_failed_including_infra'] == 4
    assert len(failed_df) == 4
    cats = dict(zip(all_df['task_idx'], all_df['failure_category']))
    assert cats[1] == 'success'
    assert cats[2] == 'domain_omission'
    assert cats[3] == 'tool_omission_in_selected_domain'
    assert cats[4] == 'execution_error_or_read_tool_omission'
    assert cats[5] == 'domain+tool_omission'
    miss_dom = dict(zip(failed_df['task_idx'], failed_df['missing_domains']))
    assert miss_dom[2] == ['calendar'] and miss_dom[5] == ['project_management']
    assert fail_sum['side_effects_in_failed'] == 1
    assert fail_sum['agent_errors_in_failed'] == {'AGENT_STOPPED': 1}

    report_md, out_df = analyse(df, B=100)
    assert 'Test Set Summary (Task Success Rate & Latency)' in report_md
    assert 'Failure analysis (all tasks)' in report_md
    assert len(out_df) == 5

    with tempfile.TemporaryDirectory() as tmp:
        logs_file = Path(tmp) / 'test_logs.jsonl'
        df.to_json(logs_file, orient='records', lines=True)
        m2, t2, f2, _ = evaluate_logs(str(logs_file), save_dir=tmp, bootstrap_B=50)
        assert m2['total_tasks'] == 5 and len(t2) == 5 and len(f2) == 4
        assert (Path(tmp) / 'test_metrics_summary.json').is_file()
        assert (Path(tmp) / 'test_task_level.csv').is_file()
        assert (Path(tmp) / 'test_failed_tasks.csv').is_file()
        assert (Path(tmp) / 'failure_analysis_report.md').is_file()
    return 18


if __name__ == '__main__':
    n, selector, tasks, tools = test_selector()
    n += test_error_classification() + test_tuning() + test_latency_and_manifest(selector, tasks, tools)
    n += test_evaluation_metrics_and_failure_analysis()
    print(f'PASS: {n} regression checks (mock only, no real LLM)')
