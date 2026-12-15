"""Rebuild tables using Python 3.12 standard library only."""
import csv
import json
import random
from pathlib import Path
from statistics import mean, quantiles

ROOT = Path(__file__).resolve().parent


def load(name):
    return list(map(json.loads, (ROOT / name).read_text().splitlines()))


def save(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    fields = "answer_f1 exact_match supporting_recall total_tokens num_calls latency".split()
    return dict(n=len(rows), **{k: mean(r[k] for r in rows) for k in fields},
                complete=sum(r["supporting_recall"] == 1 for r in rows))


def main():
    rows = load("predictions.jsonl")
    conditions = (5, 25, 50, 100)
    methods = ("iterative_rag", "single_rag", "rlm")
    scores = {m: {} for m in methods}
    ids = {}
    for r in rows + load("baseline_scores.jsonl"):
        key = r["question_id"], r["distractor_count"]
        identity = r["instance_id"], r["hops"]
        table = scores[r["method"]]
        if key in table or ids.setdefault(key, identity) != identity:
            raise ValueError(key)
        table[key] = r["answer_f1"]
    questions = sorted({q for q, d in ids})
    expected = {(q, d) for q in questions for d in conditions}
    if len(questions) != 150 or any(set(t) != expected for t in scores.values()):
        raise ValueError("Incomplete comparison")
    metrics = []
    for h in ("all", 2, 3, 4):
        for d in ("all", *conditions):
            group = [r for r in rows if h in ("all", r["hops"])
                     and d in ("all", r["distractor_count"])]
            metrics.append(dict(hops=h, distractors=d, **summarize(group)))
    save("metrics.csv", metrics)
    save("conditional.csv", [dict(full_support=b, **summarize(
        [r for r in rows if (r["supporting_recall"] == 1) == b])) for b in (True, False)])
    save("comparison.csv", [dict(method=m, distractors=d,
        answer_f1=mean(v for (_, k), v in t.items() if d in ("all", k)))
        for m, t in scores.items() for d in ("all", *conditions)])
    changes = {m: [t[q, 100] - t[q, 5] for q in questions] for m, t in scores.items()}
    contrasts = changes.copy()
    for m in methods[1:]:
        contrasts["change_vs_" + m] = [a-b for a, b in zip(changes[methods[0]], changes[m])]
        contrasts["overall_vs_" + m] = [mean(scores[methods[0]][q,d] - scores[m][q,d]
                                             for d in conditions) for q in questions]
    intervals = []
    for name, values in contrasts.items():
        rng = random.Random(42)  # Identical question draws for every contrast.
        draws = [sum(rng.choices(values, k=150))/150 for _ in range(10000)]
        cuts = quantiles(draws, n=40, method="inclusive")
        intervals.append(dict(contrast=name, estimate=mean(values), low=cuts[0], high=cuts[-1]))
    save("bootstrap.csv", intervals)


if __name__ == "__main__":
    main()
