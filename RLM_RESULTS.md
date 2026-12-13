# Final RLM Evaluation Results

**All 600 evaluation instances are recorded: 577 `ok`, 13 `budget_exhausted`, and 10 `error`.** Every outcome is retained in the reported scores; completion of the evaluation does not mean all instances succeeded.

[Sanitized teammate package](results/rlm_share.zip) · [Technical summary](RLM_SUMMARY.md) · [Package instructions](results/rlm_share/README.md)

The package follows the single-pass RAG layout on main: [predictions](results/rlm_share/predictions.jsonl), [metrics](results/rlm_share/metrics.csv), [conditional results](results/rlm_share/conditional.csv), [paired intervals](results/rlm_share/bootstrap.csv), and [configuration](results/rlm_share/config.json). It excludes the pilot and raw operational logs.

Rebuild and verify offline from the repository root:

```bash
.venv311/bin/python results/rlm_share/analyze_rlm.py --labels data/generated/labels.json
```

Omit `--labels` to reproduce the tables from saved scores alone; the package also works independently with Python 3.11 and its pinned NumPy dependency.

## Overall results

| Metric | Result |
| --- | --- |
| Unique questions / evaluated instances | 150 / 600 |
| Answer F1 | 42.03% |
| Exact match | 33.50% |
| Supporting-passage exposure recall | 68.76% |
| All annotated support IDs accessed | 36.50% |
| Average reported tokens | 6,146.83 |
| Average generation calls | 5.085 |
| Average method latency | 3.894 seconds |
| Nonempty ok outcomes | 577/600 (96.17%) |
| Failures / missing answers | 23/600 (3.83%) |
| Unknown usage / observed token overruns | 0 / 0 |

`ok` indicates returned text, not a correct answer; nonempty abstentions can be `ok`. Full support-ID coverage does not imply full passage text or every necessary fact was exposed. All means include failed instances.

## Results by distractor count

Each condition contains the same 150 questions.

| Distractors | F1 | EM | Support recall | All supports accessed | Tokens | Failure rate |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 46.46% | 36.00% | 73.56% | 43.33% | 6103.50 | 3.33% |
| 25 | 47.35% | 39.33% | 70.89% | 41.33% | 6198.09 | 2.67% |
| 50 | 38.92% | 30.00% | 67.78% | 32.00% | 6059.12 | 4.67% |
| 100 | 35.36% | 28.67% | 62.83% | 29.33% | 6226.61 | 4.67% |

F1 declines by 11.10 percentage points from 5 to 100 distractors, but increases slightly at 25; this is not a monotonic curve.

## Results by hop count

Each hop group contains 50 questions and 200 instances.

| Hops | F1 | EM | Support recall | All supports accessed | Tokens | Failure rate |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 60.19% | 47.50% | 85.50% | 72.50% | 5757.56 | 1.50% |
| 3 | 42.48% | 32.50% | 67.17% | 25.50% | 6136.77 | 6.00% |
| 4 | 23.40% | 20.50% | 53.62% | 11.50% | 6546.17 | 4.00% |

## Complete 3 × 4 breakdown

Each cell contains 50 instances; operational metrics for every cell are in `metrics.csv`.

### Answer F1

| Hops | 5 distractors | 25 distractors | 50 distractors | 100 distractors |
| --- | --- | --- | --- | --- |
| 2 | 59.60% | 72.44% | 57.59% | 51.13% |
| 3 | 49.96% | 43.34% | 39.61% | 37.02% |
| 4 | 29.83% | 26.28% | 19.57% | 17.93% |

### Exact match

| Hops | 5 distractors | 25 distractors | 50 distractors | 100 distractors |
| --- | --- | --- | --- | --- |
| 2 | 40.00% | 62.00% | 48.00% | 40.00% |
| 3 | 40.00% | 34.00% | 26.00% | 30.00% |
| 4 | 28.00% | 22.00% | 16.00% | 16.00% |

### Supporting-passage exposure recall

| Hops | 5 distractors | 25 distractors | 50 distractors | 100 distractors |
| --- | --- | --- | --- | --- |
| 2 | 89.00% | 91.00% | 84.00% | 78.00% |
| 3 | 72.67% | 68.67% | 63.33% | 64.00% |
| 4 | 59.00% | 53.00% | 56.00% | 46.50% |

### All annotated support IDs accessed

| Hops | 5 distractors | 25 distractors | 50 distractors | 100 distractors |
| --- | --- | --- | --- | --- |
| 2 | 80.00% | 82.00% | 68.00% | 60.00% |
| 3 | 34.00% | 28.00% | 16.00% | 24.00% |
| 4 | 16.00% | 14.00% | 12.00% | 4.00% |

## Paired bootstrap intervals

Changes are 100 minus 5 distractors, using 10,000 paired question resamples with NumPy `default_rng(42)`; score changes are percentage points.

| Metric | Change | 95% percentile interval |
| --- | --- | --- |
| Answer F1 (pp) | -11.10 | [-17.44, -4.83] |
| Exact match (pp) | -7.33 | [-14.00, -0.67] |
| Supporting recall (pp) | -10.72 | [-15.44, -6.00] |
| All supports accessed (pp) | -14.00 | [-21.33, -7.33] |
| Tokens | +123.11 | [-91.98, +347.38] |
| Method latency (s) | -0.20 | [-0.32, -0.07] |
| Generation calls | -0.39 | [-0.55, -0.23] |

All four quality/exposure intervals exclude zero; the token-change interval includes zero. The latency interval describes recorded method time, not controlled hardware performance.

| Hops | F1 change (pp) | 95% percentile interval |
| --- | --- | --- |
| 2 | -8.47 | [-17.27, -0.50] |
| 3 | -12.94 | [-24.56, -1.37] |
| 4 | -11.90 | [-24.38, -0.15] |

Differences between hop-specific declines require a separate interaction test.

## Answer quality conditional on support exposure

| Coverage | Instances | Mean F1 | EM | Exact answers | Partial F1 | Zero F1 |
| --- | --- | --- | --- | --- | --- | --- |
| complete | 219 | 72.27% | 60.27% | 132 | 50 | 37 |
| incomplete | 381 | 24.64% | 18.11% | 69 | 63 | 249 |

Of 286 zero-F1 outcomes, 249 had incomplete support-ID coverage. This association does not establish causation, and exposed excerpts may omit relevant facts.

## Representative paired cases

- **Stable correct answer:** “Who was married to the star of No Escape?” (`2hop__765678_310556`) returned the reference “John Profumo” under all four conditions, with both support IDs accessed. The published single-pass report describes this same question failing at 100 distractors.
- **Deterioration with noise:** “On what date did Battle of the birth place of Marzuki Alie end?” (`2hop__748615_123956`) returned the reference “15 February 1942” with 5 distractors and 100% support recall, but “1 May 1898” with 100 distractors and 50% support recall.

These selected cases illustrate outcomes, not independent evidence of causality; full source text and references are excluded from the downloadable package.

## Failures and usage

| Terminal outcome | Count | Interpretation |
| --- | --- | --- |
| `ok` | 577 | Returned nonempty text; correctness is scored separately |
| `budget_exhausted` | 13 | Prompt left no output allowance; no final generation |
| `error` / `provenance` | 9 | Generated code failed the parse check before execution |
| `error` / `runtime` | 1 | Sandbox model override was rejected |

These failures were not rerun or removed; they retain zero F1/EM and observed recall and usage. They are part of this implementation's measured reliability, not evidence that all RLM implementations fail similarly.

| Usage measure | Total |
| --- | --- |
| Reported input tokens | 3,514,117 |
| Reported output tokens | 173,982 |
| Reported total tokens | 3,688,099 |
| Generation attempts | 3,051 |
| Token-count requests | 3,619 |
| Maximum instance usage | 7,996 / 8,000 |
| Mean budget utilization | 76.84% |
| Recorded API errors / unknown usage / overruns | 0 / 0 / 0 |

The log has exactly one method invocation per instance, so retry-inclusive aliases equal the recorded invocation metrics. Input plus output reconciles with every provider total; thinking tokens were not separately reported. No billing export was supplied, so no dollar cost is claimed. Method latency includes Docker and model work, excludes outer worker startup, and is not total wall-clock duration.

## Descriptive comparison with single-pass RAG

The frozen input and label fingerprints match the [single-pass package on main](https://github.com/abiswas14/RLMvsRAG/tree/main/results/single_rag_share); the model settings and 8,000-token cap match.

| Measure | Single-pass RAG | RLM |
| --- | --- | --- |
| Overall F1 | 42.87% | 42.03% |
| F1 at 5 distractors | 64.43% | 46.46% |
| F1 at 100 distractors | 27.73% | 35.36% |
| 5-to-100 F1 change | −36.70 pp | -11.10 pp |
| Overall exact match | 32.83% | 33.50% |
| Average reported tokens | 735.12 | 6146.83 |
| Terminal failures | 0/600 | 23/600 |

RLM has a smaller observed decline and a higher high-noise F1, but starts lower and uses 8.36× the reported tokens. Overall F1 is similar; no paired cross-method significance test is included here. This is an equal-maximum-budget comparison, not equal actual compute.

## Verification and scope

- Verified 600 unique instance IDs, 150 question IDs, four conditions per question, and 50 instances in each of the 12 cells.
- Rescored all F1, EM, recall, failure, and missing-answer fields against the checksum-verified frozen labels.
- Reconciled per-call provider totals, recorded exposure IDs, and every instance's token budget; no unknown usage was excluded.
- Confirmed the current implementation matches the recorded code fingerprint; the source commit and individual file hashes are in `config.json`.
- Reproduced aggregate tables and bootstrap intervals from the sanitized export; the package contains no raw passages, prompts, generated code, or credentials.

These results describe this project's RLM adaptation, model, and prompt under the fixed budget. The logs do not identify call depth, so they cannot isolate recursion's contribution. Each condition has one generation trajectory; confidence intervals represent question-sampling uncertainty, not repeated model generations. Strict reference matching and incomplete source support remain limitations. Dataset, scoring, model configuration, and evaluation predictions were not changed while preparing this report.
