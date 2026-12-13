"""Offline aggregation for the frozen single-pass baseline. Requires NumPy only."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
HOPS = (2, 3, 4)
COUNTS = (5, 25, 50, 100)
METRICS = ('answer_f1', 'exact_match', 'supporting_recall', 'full_evidence',
           'total_tokens', 'input_tokens', 'output_tokens', 'latency', 'num_calls',
           'count_requests', 'all_generation_attempts', 'all_count_requests',
           'all_method_seconds', 'cost_usd', 'failed', 'api_error', 'missing_answer',
           'budget_exhausted', 'overrun_tokens', 'rate_limited', 'unknown_usage_attempts')
SEED = 42
DRAWS = 10000


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, rows):
    with (HERE / (name + '.csv')).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def validate(rows):
    if len(rows) != 600 or len({r['instance_id'] for r in rows}) != 600:
        raise ValueError('Expected 600 unique predictions')
    if len({r['question_id'] for r in rows}) != 150:
        raise ValueError('Expected 150 unique questions')
    cells = Counter((r['hops'], r['distractor_count']) for r in rows)
    if cells != {(h, d): 50 for h in HOPS for d in COUNTS}:
        raise ValueError('Unbalanced evaluation cells')
    for r in rows:
        if r['status'] != 'ok' or r['all_generation_attempts'] != 1 + r['http_429'] + r['http_503']:
            raise ValueError('Invalid attempt counts')
        if r['all_generation_attempts'] != r['num_calls'] + r['earlier_generation_attempts']:
            raise ValueError('Retry accounting mismatch')


def verify_scores(rows, path, expected):
    """Independently rescore with the evaluator supplied beside this script."""
    from evaluate import evaluate_run
    if sha(path) != expected:
        raise ValueError('Frozen label checksum mismatch')
    labels = json.loads(path.read_bytes())
    for r in rows:
        scored = evaluate_run(r, labels[r['instance_id']])
        if any(scored[k] != r[k] for k in METRICS[:3]):
            raise ValueError('Score mismatch for ' + r['instance_id'])
    print('Verified all 600 answers and evidence scores against frozen labels.')


def summarize(group,h,d):
    return dict(hops=h,distractors=d,n=len(group),**{m:mean(float(r[m]) for r in group) for m in METRICS})


def bootstrap(rows,h):
    # Resample paired question differences, never independent condition rows.
    pairs=defaultdict(dict)
    for r in rows:
        pairs[r['question_id']][r['distractor_count']]=r
    assert all(set(p)==set(COUNTS) for p in pairs.values())
    delta=np.array([[float(pairs[q][100][m])-float(pairs[q][5][m]) for m in METRICS] for q in sorted(pairs)])
    rng=np.random.default_rng(SEED)
    draws=rng.integers(0,len(delta),size=(DRAWS,len(delta)))
    for m,v in zip(METRICS,delta.T):
        lo,hi=np.quantile(v[draws].mean(axis=1),[.025,.975])
        yield dict(hops=h,metric=m,n_questions=len(delta),change_100_minus_5=v.mean(),lower95=lo,upper95=hi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, help='Optional frozen labels for rescoring')
    args = parser.parse_args()
    config = json.loads((HERE/'config.json').read_bytes())
    predictions = HERE/'predictions.jsonl'
    if sha(predictions) != config['predictions_sha256']:
        raise ValueError('Prediction file checksum mismatch')
    rows = jsonl(predictions)
    validate(rows)
    if args.labels:
        verify_scores(rows, args.labels, config['label_sha256'])
    summary,conditional,intervals=[],[],[]
    for h in ('all',*HOPS):
        group=[r for r in rows if h=='all' or r['hops']==h]
        intervals.extend(bootstrap(group,h))
        for d in ('all',*COUNTS):
            cell=[r for r in group if d=='all' or r['distractor_count']==d]
            summary.append(summarize(cell,h,d))
            for full in (1,0):
                sub=[r for r in cell if r['full_evidence']==full]
                if sub:
                    conditional.append(dict(evidence='complete' if full else 'incomplete',
                        **summarize(sub,h,d),exact=sum(r['exact_match'] for r in sub),
                        zero_f1=sum(r['answer_f1']==0 for r in sub),
                        partial_f1=sum(0<r['answer_f1']<1 for r in sub)))
    save('metrics',summary)
    save('conditional',conditional)
    save('bootstrap',intervals)

    totals = {m:sum(r[m] for r in rows) for m in (*METRICS, 'http_429', 'http_503', 'earlier_generation_attempts')}
    obj = dict(config=config, totals=totals, max_tokens=max(r['total_tokens'] for r in rows),
               metrics=summary, conditional=conditional, bootstrap=intervals)
    (HERE/'aggregate.json').write_text(json.dumps(obj, indent=2)+'\n', encoding='utf-8')
    print(f"Rebuilt {len(rows)} instances, {totals['all_generation_attempts']} generation attempts.")


if __name__ == '__main__':
    main()
