"""Offline scoring. Only the evaluator receives labels."""
import re
import string
from collections import Counter
from statistics import mean


def normalize_answer(text: str) -> str:
    """Match MuSiQue's English answer normalization."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def answer_f1(prediction: str, reference: str) -> float:
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(reference).split()
    if not pred or not gold:
        return float(pred == gold)
    overlap = (Counter(pred) & Counter(gold)).total()
    return 2 * overlap / (len(pred) + len(gold))


def exact_match(prediction: str, reference: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(reference))


def supporting_recall(accessed: list[str], supporting: list[str]) -> float:
    gold = set(supporting)
    if not gold:
        raise ValueError("Answerable questions require supporting IDs")
    return len(gold.intersection(accessed)) / len(gold)


def evaluate_run(result: dict, label: dict) -> dict:
    """Attach metrics without copying gold answers into the run log."""
    status = result["status"]
    if status not in {"ok", "budget_exhausted", "error"}:
        raise ValueError(f"Unknown status: {status}")
    answer = result["answer"].strip()
    refs = [label["answer"], *label.get("answer_aliases", [])]
    failed = status != "ok" or not answer
    return {
        **result,
        "answer_f1": 0.0 if failed else max(answer_f1(answer, r) for r in refs),
        "exact_match": 0 if failed else max(exact_match(answer, r) for r in refs),
        "supporting_recall": supporting_recall(result["accessed_passages"], label["supporting_ids"]),
        "missing_answer": not answer,
        "failed": failed,
    }


def aggregate(rows: list[dict]) -> dict:
    """Summarize scored runs, retaining failures and flagging unknown usage."""
    if not rows:
        raise ValueError("No scored runs")
    known = [r["total_tokens"] for r in rows if r["total_tokens"] is not None]
    calls = [r["num_calls"] for r in rows if r["num_calls"] is not None]
    return {
        "runs": len(rows),
        **{f"mean_{k}": mean(r[k] for r in rows) for k in (
            "answer_f1", "exact_match", "supporting_recall", "latency"
        )},
        "mean_num_calls": mean(calls) if calls else None,
        "unknown_call_runs": len(rows) - len(calls),
        "mean_total_tokens": mean(known) if known else None,
        "unknown_usage_runs": len(rows) - len(known),
        "failure_rate": mean(r["failed"] for r in rows),
        "missing_answer_rate": mean(r["missing_answer"] for r in rows),
        "budget_exhaustion_rate": mean(r["status"] == "budget_exhausted" for r in rows),
        "error_rate": mean(r["status"] == "error" for r in rows),
        "api_error_rate": mean(r.get("error_type") == "api" for r in rows),
    }
