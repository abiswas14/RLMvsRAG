"""Reproduce the frozen RLM results offline using NumPy and the bundled evaluator."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
HOPS = (2, 3, 4)
COUNTS = (5, 25, 50, 100)
METRICS = ('answer_f1', 'exact_match', 'supporting_recall', 'full_evidence',
           'total_tokens', 'input_tokens', 'output_tokens', 'latency', 'num_calls',
           'count_requests', 'all_generation_attempts', 'all_count_requests',
           'all_method_seconds', 'failed', 'api_error', 'missing_answer',
           'budget_exhausted', 'error', 'overrun_tokens', 'unknown_usage_attempts')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, rows):
    with (HERE / (name + '.csv')).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def validate(rows, config):
    if len(rows) != 600 or len({r['instance_id'] for r in rows}) != 600:
        raise ValueError('Expected 600 unique evaluation instances')
    questions = defaultdict(list)
    for row in rows:
        questions[row['question_id']].append(row)
    if len(questions) != 150:
        raise ValueError('Expected 150 unique questions')
    if Counter((r['hops'], r['distractor_count']) for r in rows) != {
            (h, d): 50 for h in HOPS for d in COUNTS}:
        raise ValueError('Unbalanced evaluation cells')
    for group in questions.values():
        if len({r['hops'] for r in group}) != 1 or Counter(r['distractor_count'] for r in group) != Counter(COUNTS):
            raise ValueError('Invalid paired conditions')
    for row in rows:
        if any(row[k] != config[k] for k in ('method', 'model', 'token_budget',
                'thinking_level', 'temperature', 'max_output_tokens', 'final_reserve')):
            raise ValueError('Inconsistent experiment settings')
        if row['status'] not in ('ok', 'budget_exhausted', 'error'):
            raise ValueError('Unknown terminal status')
        expected = dict(full_evidence=row['supporting_recall'] == 1,
                        missing_answer=not row['answer'].strip(),
                        failed=row['status'] != 'ok' or not row['answer'].strip(),
                        budget_exhausted=row['status'] == 'budget_exhausted',
                        error=row['status'] == 'error', api_error=row['error_type'] == 'api')
        if any(row[k] != v for k, v in expected.items()):
            raise ValueError('Invalid derived outcome flags')
        if row['failed'] and (row['answer_f1'] != 0 or row['exact_match'] != 0):
            raise ValueError('Failed instances must retain zero answer scores')
        if any(not 0 <= row[k] <= 1 for k in METRICS[:4]):
            raise ValueError('Invalid score')
        if (row['total_tokens'] != row['input_tokens'] + row['output_tokens'] or
                row['known_tokens'] != row['total_tokens'] or
                row['overrun_tokens'] != max(0, row['total_tokens'] - row['token_budget'])):
            raise ValueError('Token accounting mismatch')
        if (row['attempt'] != 1 or row['unknown_usage_attempts'] != 0 or
                row['all_generation_attempts'] != row['num_calls'] or
                row['all_count_requests'] != row['count_requests'] or
                row['all_method_seconds'] != row['latency']):
            raise ValueError('Unexpected retries or unknown usage in this frozen export')


def verify_scores(rows, path, expected):
    from evaluate import evaluate_run
    if sha(path) != expected:
        raise ValueError('Frozen label checksum mismatch')
    labels = json.loads(path.read_bytes())
    if set(labels) != {r['instance_id'] for r in rows}:
        raise ValueError('Label coverage mismatch')
    for row in rows:
        label = labels[row['instance_id']]
        scored = evaluate_run(row, label)
        if any(scored[k] != row[k] for k in (*METRICS[:3], 'failed', 'missing_answer')):
            raise ValueError('Score mismatch for ' + row['instance_id'])
        if any(row[k] != label[k] for k in ('question_id', 'hops', 'distractor_count')):
            raise ValueError('Label metadata mismatch')
    print('Verified all 600 instances against frozen labels, including failures.')


def summarize(group, hops, count):
    return dict(hops=hops, distractors=count, n=len(group),
                **{metric: mean(float(r[metric]) for r in group) for metric in METRICS})


def bootstrap(rows, hops, config):
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row['question_id']][row['distractor_count']] = row
    delta = np.array([[float(pairs[q][100][m]) - float(pairs[q][5][m])
                       for m in METRICS] for q in sorted(pairs)])
    rng = np.random.default_rng(config['bootstrap_seed'])
    draws = rng.integers(0, len(delta), size=(config['bootstrap_draws'], len(delta)))
    for metric, values in zip(METRICS, delta.T):
        low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
        yield dict(hops=hops, metric=metric, n_questions=len(delta),
                   change_100_minus_5=values.mean(), lower95=low, upper95=high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, help='Optional frozen labels for rescoring')
    args = parser.parse_args()
    config = json.loads((HERE / 'config.json').read_bytes())
    predictions = HERE / 'predictions.jsonl'
    if sha(predictions) != config['predictions_sha256']:
        raise ValueError('Prediction checksum mismatch')
    rows = [json.loads(line) for line in predictions.read_text(encoding='utf-8').splitlines()]
    validate(rows, config)
    if args.labels:
        verify_scores(rows, args.labels, config['label_sha256'])
    summary, conditional, intervals = [], [], []
    for hops in ('all', *HOPS):
        group = [r for r in rows if hops == 'all' or r['hops'] == hops]
        intervals.extend(bootstrap(group, hops, config))
        for count in ('all', *COUNTS):
            cell = [r for r in group if count == 'all' or r['distractor_count'] == count]
            summary.append(summarize(cell, hops, count))
            for full in (1, 0):
                subset = [r for r in cell if r['full_evidence'] == full]
                if subset:
                    conditional.append(dict(evidence='complete' if full else 'incomplete',
                        **summarize(subset, hops, count), exact=sum(r['exact_match'] for r in subset),
                        zero_f1=sum(r['answer_f1'] == 0 for r in subset),
                        partial_f1=sum(0 < r['answer_f1'] < 1 for r in subset)))
    save('metrics', summary)
    save('conditional', conditional)
    save('bootstrap', intervals)
    totals = {metric: sum(r[metric] for r in rows) for metric in METRICS}
    result = dict(config=config, totals=totals, max_tokens=max(r['total_tokens'] for r in rows),
                  statuses=dict(Counter(r['status'] for r in rows)),
                  error_types=dict(Counter(r['error_type'] for r in rows if r['error_type'])),
                  metrics=summary, conditional=conditional, bootstrap=intervals)
    (HERE / 'aggregate.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"Rebuilt {len(rows)} instances, {totals['all_generation_attempts']} generation attempts.")


if __name__ == '__main__':
    main()
