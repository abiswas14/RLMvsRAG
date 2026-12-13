# RLM · MuSiQue-Ans dev · Seed 42

This package contains all 600 scored evaluation instances: 150 questions in four nested distractor conditions, excluding the separate pilot. There are 577 `ok`, 13 `budget_exhausted`, and 10 `error` outcomes; all are retained. Read [RLM_SUMMARY.md](RLM_SUMMARY.md) for methods, findings, and limitations, and [config.json](config.json) for settings and fingerprints.

## Reproduce offline

Extract the ZIP and enter its `rlm_share` directory, or use `results/rlm_share` in the repository. Use Python 3.11 and install the pinned NumPy dependency if needed:

```bash
python -m pip install -r requirements.txt
python analyze_rlm.py
```

The script checks the prediction checksum, validates the 600-instance design and accounting, and rebuilds `metrics.csv`, `conditional.csv`, `bootstrap.csv`, and `aggregate.json`. Analysis requires no API key, network, Docker, or RLM SDK once NumPy is installed. To independently rescore using the separately held frozen labels, supply their path:

```bash
python analyze_rlm.py --labels /path/to/data/generated/labels.json
```

The label checksum must match `config.json`; the bundled `evaluate.py` is an unchanged copy of the experiment's evaluator. From the repository root, use `python results/rlm_share/analyze_rlm.py --labels data/generated/labels.json`.

## Shared fields and paired comparisons

Join methods by `instance_id` after checking `input_sha256`, `label_sha256`, and the shared generation settings. Pair distractor conditions by `question_id`. Each question appears once under 5, 25, 50, and 100 distractors.

- `predictions.jsonl` contains generated answers, opaque passage IDs, outcome flags, usage, and scores; each record is one terminal instance, including failures.
- `metrics.csv` provides the 12 cells, marginal means, and overall mean; `n` is the denominator, including failed runs.
- `conditional.csv` separates instances with all versus fewer than all annotated support IDs accessed and includes exact, partial-F1, and zero-F1 counts.
- `bootstrap.csv` reports 100-minus-5 changes from 10,000 paired question resamples, using sorted question IDs and NumPy `default_rng(42)`, with 2.5% and 97.5% percentile endpoints.
- `aggregate.json` combines the tables, totals, maximum usage, and outcome counts; `SHA256SUMS` covers the package files except the checksum manifest itself.

Scores and outcome means are fractions; multiply by 100 for percentages or percentage-point differences. `full_evidence` means every annotated supporting passage ID was exposed to a response-bearing model call, possibly only through an excerpt. It does not establish that complete passages or every necessary fact were seen. Local Python scans and ID-only output do not count as exposure.

## Failures and usage

Failed and blank runs have zero answer F1 and exact match, while their observed supporting recall and token costs remain included. An `ok` result means the method returned text; an incorrect answer or a nonempty abstention can still be `ok`. No semantic abstention classifier was applied.

The raw evaluation log contains exactly one invocation per instance and no recorded generation errors. Thus `all_generation_attempts = num_calls`, `all_count_requests = count_requests`, and `all_method_seconds = latency`; these aliases match the single-pass package's operational columns. There are 3,051 generation calls and 3,619 token-count requests, with 3,688,099 reported tokens and no unknown usage or budget overruns. A budget refusal is not an overrun.

Latency measures the method invocation, including its Docker work and model calls, but excludes the runner's outer process startup. Summed method seconds are not wall-clock experiment duration. No billing export was supplied, so monetary cost is not estimated. Thinking tokens were not separately reported; input plus output equals the provider total for this log.

## Export boundaries

The package excludes dataset passages, question text, reference answers, aliases, gold support IDs, model prompts, generated code, call payloads, raw error messages, credentials, and operational logs. Predictions naturally contain answer text. Keep these scored analysis artifacts out of model inputs and generated-code environments. `raw_sha256` identifies the original local log without including it in the package.
