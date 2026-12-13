"""Plan by default. Only --execute invokes a method. See README for examples."""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from dotenv import load_dotenv

from evaluate import aggregate, evaluate_run
from prepare_dataset import COUNTS, DATA, HOPS, OUT, SEED, build, load_dev, normalize, validate

ROOT = DATA.parent
METHODS = ("single_rag", "iterative_rag", "rlm")
BUDGET = 8000


def dataset(pilot: bool, seed: int) -> tuple[list[dict], dict]:
    """Keep pilot questions disjoint from the frozen 150, even for duplicate wording."""
    inputs = json.loads((OUT / "inputs.json").read_bytes())
    labels = json.loads((OUT / "labels.json").read_bytes())
    rows = load_dev()
    validate(rows, inputs, labels)
    if not pilot:
        return inputs, labels

    excluded = {normalize(x["question"]) for x in inputs}
    inputs, labels = build(rows, exclude=excluded, per_hop=3, seed=seed)
    validate(rows, inputs, labels, per_hop=3)
    if any(normalize(x["question"]) in excluded for x in inputs):
        raise ValueError("Pilot overlaps evaluation questions")
    folder = OUT / f"pilot-{seed}"
    folder.mkdir(exist_ok=True)
    for name, obj in (("inputs", inputs), ("labels", labels)):
        (folder / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return inputs, labels


def select(inputs, labels, hops, counts, questions, seed):
    """Sample questions round-robin across shuffled strata, then expand conditions."""
    groups = defaultdict(set)
    for x in inputs:
        label = labels[x["id"]]
        if label["hops"] in hops and label["distractor_count"] in counts:
            groups[label["hops"]].add(label["question_id"])
    rng = random.Random(seed)
    strata = [sorted(groups[h]) for h in sorted(set(hops))]
    for group in strata:
        rng.shuffle(group)
    rng.shuffle(strata)
    ordered = [q for batch in zip(*strata, strict=True) for q in batch]
    if questions is not None and not 1 <= questions <= len(ordered):
        raise ValueError(f"Choose between 1 and {len(ordered)} questions")
    selected = set(ordered[:questions])
    return [x for x in inputs if labels[x["id"]]["question_id"] in selected
            and labels[x["id"]]["distractor_count"] in counts]


def worker(method: str) -> None:
    """Fresh interpreter. No labels, instance metadata or evaluator state on stdin."""
    from contextlib import redirect_stdout

    def block_data(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            if Path(os.fsdecode(args[0])).resolve().is_relative_to(DATA):
                raise PermissionError("Methods cannot open dataset files")

    sys.addaudithook(block_data)
    with redirect_stdout(sys.stderr):
        fn = import_module("methods." + method).answer_question
        result = fn(**json.load(sys.stdin))
    print(json.dumps(result, allow_nan=False))


def invoke(method: str, x: dict) -> dict:
    """Send only allowlisted method arguments to a separate Python process."""
    payload = {"question": x["question"], "token_budget": BUDGET,
               "passages": [{k: p[k] for k in ("id", "title", "text")} for p in x["passages"]]}
    cmd = [sys.executable, "-c", "import run_experiments as r,sys; r.worker(sys.argv[1])", method]
    if sys.platform == "darwin":
        profile = f'(version 1)(allow default)(deny file-read* (subpath {json.dumps(str(DATA))}))'
        cmd = ["/usr/bin/sandbox-exec", "-p", profile, *cmd]
    proc = subprocess.run(cmd, input=json.dumps(payload), text=True, capture_output=True, cwd=ROOT)
    if proc.returncode:
        raise RuntimeError("Method worker failed. Check method implementation and sandbox.")
    return json.loads(proc.stdout)


def history(path: Path, config: dict) -> dict:
    """Keep the latest attempt per instance. Repair only an interrupted last line."""
    latest = {}
    if not path.exists():
        return latest
    with path.open("rb+") as f:
        while line := f.readline():
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if line.endswith(b"\n") or not (line.startswith(b'{"instance_id"') or b'{"instance_id"'.startswith(line)):
                    raise
                f.seek(-len(line), os.SEEK_CUR)
                f.truncate()
                print("Removed incomplete final JSONL record", file=sys.stderr)
                break
            if row.get("config") != config:
                raise ValueError("Incompatible result log. Choose another --output.")
            latest[row["instance_id"]] = row
            if not line.endswith(b"\n"):
                f.write(b"\n")
    return latest


def run(inputs, labels, config, path, *, retry_errors=False, call=invoke):
    """Persist every attempt before advancing. Summaries use latest selected records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    latest = history(path, config)
    method = config["method"]
    with path.open("a", encoding="utf-8") as log:
        for i, x in enumerate(inputs, 1):
            key = x["id"]
            previous = latest.get(key)
            prefix = f"[{i}/{len(inputs)}] {key}"
            if previous and not (retry_errors and previous["status"] == "error"):
                print(prefix, "skipped", previous["status"], flush=True)
                continue
            start = time.perf_counter()
            try:
                result = call(method, x)
            except Exception as exc:
                # Unknown worker failures must not be labeled API or budget failures.
                result = dict(answer="", accessed_passages=[], total_tokens=None,
                              num_calls=None, latency=time.perf_counter() - start,
                              status="error", error_type="worker", error=type(exc).__name__)
            label = labels[key]
            row = {"instance_id": key, **evaluate_run(result, label),
                   "question_id": label["question_id"], "hops": label["hops"],
                   "distractor_count": label["distractor_count"], "method": method,
                   "config": config, "attempt": previous["attempt"] + 1 if previous else 1}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            os.fsync(log.fileno())
            latest[key] = row
            print(prefix, row["status"], row.get("error_type") or "", flush=True)
            if row.get("error_type") in ("worker", "configuration"):
                break
    return [latest[x["id"]] for x in inputs if x["id"] in latest]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--hops", nargs="+", type=int, choices=HOPS, default=HOPS)
    parser.add_argument("--distractors", nargs="+", type=int, choices=COUNTS, default=COUNTS)
    parser.add_argument("--questions", type=int, help="Total distinct questions across selected hops")
    parser.add_argument("--pilot", action="store_true", help="Separate sample of 3 questions per hop")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true", help="Permit real model calls")
    parser.add_argument("--retry-errors", action="store_true", help="Retry error records only")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    model = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
    inputs, labels = dataset(args.pilot, args.seed)
    split = "pilot" if args.pilot else "evaluation"
    digest = sha256(json.dumps([inputs, labels], sort_keys=True).encode()).hexdigest()
    files = [ROOT / f"methods/{args.method}.py", ROOT / "llm_client.py",
             ROOT / "retriever.py", ROOT / "evaluate.py"]
    if args.method == "rlm":
        files.extend(ROOT / f"methods/rlm_{part}.py" for part in ("backend", "runtime", "tracking"))
    code = sha256(b"".join(p.read_bytes() for p in files)).hexdigest()
    config = dict(method=args.method, model=model, seed=args.seed, split=split, code_sha256=code,
                  dataset_sha256=digest, token_budget=BUDGET)
    try:
        plan = select(inputs, labels, args.hops, args.distractors, args.questions, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    path = args.output or ROOT / "results" / f"{args.method}_{split}_{args.seed}.jsonl"
    if path.suffix != ".jsonl":
        parser.error("Use a .jsonl result file")
    print(config)
    print(f"{len(plan)} runs -> {path}")
    print("Runs by (hops, distractors):", Counter(
        (labels[x["id"]]["hops"], labels[x["id"]]["distractor_count"]) for x in plan))
    if not args.execute:
        print("Dry run. No methods invoked.")
        return
    if not os.getenv("GEMINI_API_KEY", "").strip():
        parser.error("Missing GEMINI_API_KEY")
    rows = run(plan, labels, config, path, retry_errors=args.retry_errors)
    print("Statuses:", Counter(r["status"] for r in rows))
    print(json.dumps(aggregate(rows), indent=2))
    if len(rows) != len(plan) or any(r["status"] == "error" for r in rows):
        raise SystemExit("Incomplete or errored runs. Inspect the log before --retry-errors.")


if __name__ == "__main__":
    main()
