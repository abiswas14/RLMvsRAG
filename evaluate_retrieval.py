"""Run the single-pass BM25 diagnostic offline, without invoking generation."""
import json
from collections import defaultdict
from statistics import mean

from evaluate import supporting_recall
from methods.single_rag import retrieve_evidence
from prepare_dataset import DATA, OUT, load_dev, validate


def score(inputs: list[dict], labels: dict) -> list[dict]:
    rows = []
    for x in inputs:
        hits = retrieve_evidence(x["question"], x["passages"])
        ids = [p["id"] for p in hits]
        label = labels[x["id"]]
        gold = label["supporting_ids"]
        rows.append({
            "id": x["id"], "question_id": label["question_id"],
            "hops": label["hops"], "distractors": label["distractor_count"],
            "retrieved_ids": ids, "missing_ids": [i for i in gold if i not in ids],
            "recall": supporting_recall(ids, gold),
        })
    return rows


def main() -> None:
    inputs = json.loads((OUT / "inputs.json").read_bytes())
    labels = json.loads((OUT / "labels.json").read_bytes())
    validate(load_dev(), inputs, labels)
    rows = score(inputs, labels)
    groups = defaultdict(list)
    for r in rows:
        h, d = r["hops"], r["distractors"]
        for key in [(0, 0), (h, 0), (0, d), (h, d)]:
            groups[key].append(r["recall"])
    print("hops distractors   n   recall   complete")
    for (h, d), values in sorted(groups.items()):
        full = values.count(1)
        print(f"{h or 'all':>4} {d or 'all':>11} {len(values):3} {mean(values):8.2%}"
              f" {full:3}/{len(values)} ({full / len(values):.2%})")
    path = DATA.parent / "results/bm25_top5.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
