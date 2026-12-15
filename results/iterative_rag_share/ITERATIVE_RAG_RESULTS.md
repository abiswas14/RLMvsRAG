# Iterative RAG results

## Accuracy and sensitivity to noise

Mean answer F1 on the same 150 questions per condition, in percent.

| Method | 5 | 25 | 50 | 100 | Overall | Change, points |
|---|---:|---:|---:|---:|---:|---:|
| Iterative RAG | 71.65 | 59.99 | 53.01 | 49.95 | 58.65 | −21.70 |
| Single-pass RAG | 64.43 | 43.71 | 35.63 | 27.73 | 42.87 | −36.70 |
| RLM | 46.46 | 47.35 | 38.92 | 35.36 | 42.03 | −11.10 |

Iterative RAG led overall by 15.78 points over single-pass RAG (95% CI 11.47 to 20.35) and 16.63 points over RLM (11.17 to 21.96). Its decline was 15.01 points smaller than single-pass RAG’s (6.27 to 23.59) and 10.59 points larger than RLM’s (1.54 to 19.65). At 100 distractors, iterative RAG still led RLM by 14.59 points.

We matched instance IDs, question IDs, hop counts and distractor counts across all methods. We resampled 150 question IDs with replacement 10,000 times (seed 42), keeping all methods and noise levels together. Overall contrasts average the four conditions within question. Change contrasts subtract the baseline’s 100-minus-5 change from iterative RAG’s change. The percentile intervals are unadjusted and capture question sampling uncertainty only. Bootstrap draws can differ from earlier reports.

## Where performance fell

| Distractors | Exact match | Supporting recall | All supports accessed | Mean tokens |
|---:|---:|---:|---:|---:|
| 5 | 61.33% | 92.94% | 120/150 | 1,980 |
| 25 | 48.67% | 85.06% | 94/150 | 2,178 |
| 50 | 41.33% | 77.11% | 77/150 | 2,140 |
| 100 | 40.00% | 73.89% | 71/150 | 2,151 |

| Hops | Overall F1 | F1 at 5 | F1 at 100 | Change, points |
|---:|---:|---:|---:|---:|
| 2 | 63.31% | 74.70% | 60.86% | −13.84 |
| 3 | 63.13% | 73.75% | 55.12% | −18.62 |
| 4 | 49.51% | 66.50% | 33.88% | −32.63 |

F1 averaged 73.27% across 362 instances with complete supporting evidence and 36.42% across 238 with incomplete evidence. Access records exposure anywhere in the run. It does not establish which evidence the model used. Even with all supports accessed, 137 answers missed exact match and 61 scored zero F1. Examples include a one-year date discrepancy (two hops, f629134176672047), the North Sea instead of the English Channel (three hops, 32f363f5cb95e9f8), and region names instead of a city count (four hops, adfbdb385c923512).

## Run checks

The seed-42 evaluation used the frozen development inputs and omitted the pilot. The code and dataset hashes matched the log. Offline rescoring reproduced all 600 scores. All 2,039 generation attempts succeeded. Mean latency was 2.28 seconds excluding worker startup. Peak usage was 5,761 of 8,000 tokens. No retries or missing answers occurred. At 2,112 tokens per instance, iterative RAG used about 2.9 times the single-pass average (735) and about a third of RLM’s average (6,147). These compare reported usage in the evaluated records, excluding earlier failed attempts for single-pass RAG.

See ITERATIVE_RAG_SUMMARY.md for the method and limitations. The share package contains the data and code for the tables.
