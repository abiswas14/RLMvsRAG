# Single-pass RAG · MuSiQue-Ans dev · Seed 42

The package contains 600 scored predictions for 150 questions in four nested distractor conditions. It excludes the nine pilot questions. Read SINGLE_RAG_SUMMARY.md for methods, findings and limitations. Use config.json for settings and file fingerprints.

## Reproduce offline

Extract the ZIP, enter its directory and use Python 3.11 with NumPy 2.3.5 installed. If needed, install the pinned dependency with `python -m pip install -r requirements.txt`. Then run

```bash
python analyze_single_rag.py
```

This checks predictions.jsonl and regenerates metrics.csv, conditional.csv, bootstrap.csv and aggregate.json from the saved per-instance scores. No API key, network or project checkout is needed for analysis. To also verify F1, EM and supporting recall against separately held frozen labels, use the bundled evaluator and replace the path below with your local path.

```bash
python analyze_single_rag.py --labels ../data/generated/labels.json
```

The label checksum must match config.json. Input passages, questions, references, aliases, gold support IDs, prompts, credentials, API payloads and operational logs are excluded. Predictions can naturally mention reference answers. Use these files for analysis only and keep them out of model inputs and generated-code environments.

## Paired comparisons

Join methods on instance_id after checking input_sha256 and label_sha256. Use question_id to pair conditions. Each question contributes one instance to each of 5, 25, 50 and 100 distractors. The four objects of interest are answer_f1, exact_match, supporting_recall and full_evidence. The latter equals one if all annotated supports were accessed. Metrics are fractions. Multiply by 100 for percentages or percentage-point differences.

- metrics.csv contains 12 cells of 50 instances each, marginal means and the overall mean.
- conditional.csv groups those results by complete versus incomplete evidence. Subgroup composition changes across conditions.
- bootstrap.csv reports 100 minus 5 paired changes. The script sorts question IDs and draws 10,000 samples of paired differences with replacement using NumPy default_rng(42). Percentile endpoints are 2.5% and 97.5%, overall and by hop count.
- aggregate.json combines the tables and totals. In predictions.jsonl, answer is generated text, retrieved_passages and accessed_passages contain opaque IDs. The evaluator follows MuSiQue normalization and maximizes each metric over the reference and aliases.

## Retry and cost accounting

Count each successful prediction once. num_calls covers the successful method invocation only, including 28 earlier HTTP 429s within those invocations (628 attempts). Another 17 invocations each exhausted three 429 attempts, and two failed invocations returned HTTP 503. Thus all_generation_attempts = num_calls + earlier_generation_attempts. Use all_generation_attempts for operational reporting, 681 / 600 = 1.135. The same total equals 600 successes + 79 HTTP 429s + 2 HTTP 503s. Token counting is separate, with 619 all_count_requests. Final failure rates reflect terminal status. rate_limited flags any 429 on the instance.

latency measures seconds in the successful method invocation. all_method_seconds includes failed invocations. Both exclude process startup, external cooldowns, pacing and the daily quota pause. The first 471 predictions were completed before that pause. Configuration and scoring remained fixed.

Token totals and cost_usd cover reported usage. The standard-rate calculation uses $0.30 per million input tokens and $2.50 per million output tokens before free-tier adjustments. Two 503 responses had unknown usage, flagged by unknown_usage_attempts. The $0.04 safety reserve for them is excluded from reported cost. Rejected 429s were counted as zero tokens.
