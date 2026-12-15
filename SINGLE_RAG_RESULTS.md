# Final Single-Pass RAG Evaluation Results

**All 600 evaluation instances completed successfully.** The experiment preserved the frozen dataset, original methodology and model configuration, and remained within the authorized $0.50 budget.

### Saved results

[Sanitized teammate package](results/single_rag_share.zip) · [Technical summary](SINGLE_RAG_SUMMARY.md)

To reproduce the tables from the checked-in predictions, run `python results/single_rag_share/analyze_single_rag.py` from the repository root. Add `--labels data/generated/labels.json` to rescore against the frozen references. Both commands run offline.

- [Scored predictions](results/single_rag_share/predictions.jsonl)
- [Aggregate metrics](results/single_rag_share/metrics.csv)
- [Conditional results](results/single_rag_share/conditional.csv)
- [Bootstrap confidence intervals](results/single_rag_share/bootstrap.csv)
- [Experiment configuration](results/single_rag_share/config.json)

---

## 1. Overall results

| Metric | Result |
|---|---:|
| Unique questions | 150 |
| Completed instances | 600/600 |
| **Answer F1** | **42.87%** |
| **Exact Match** | **32.83%** |
| **Supporting-passage recall** | **67.61%** |
| **Full evidence retrieval rate** | **35.50%** |
| Average tokens | 735.12 |
| Average method time including retries | 0.97 seconds |
| Generation attempts per completed instance including retries | 1.135 |
| Completion rate | 100% |
| Budget violations | 0 |
| Reported usage cost | $0.1493 |

---

## 2. Results by distractor count

Each condition contains the same 150 questions.

| Distractors | Answer F1 | Exact Match | Support Recall | Full Evidence | Avg. Tokens |
|---:|---:|---:|---:|---:|---:|
| 5 | **64.43%** | 52.00% | 90.72% | 71.33% | 735 |
| 25 | 43.71% | 34.67% | 68.22% | 28.67% | 741 |
| 50 | 35.63% | 25.33% | 59.61% | 22.00% | 742 |
| 100 | 27.73% | 19.33% | 51.89% | 20.00% | 722 |
| **Overall** | **42.87%** | **32.83%** | **67.61%** | **35.50%** | **735** |

### Answer F1 degradation

```text
  5  ████████████████████████████████  64.43%
 25  ██████████████████████            43.71%
 50  ██████████████████                35.63%
100  ██████████████                    27.73%
```

### Supporting-passage recall degradation

```text
  5  ████████████████████████████████████  90.72%
 25  ███████████████████████████           68.22%
 50  ████████████████████████              59.61%
100  █████████████████████                 51.89%
```

**The main finding is that increasing distractors from 5 to 100 reduced Answer F1 by 36.70 percentage points**, while average token consumption remained relatively stable.

This is directly relevant to our research question about robustness to increasing corpus noise.

---

## 3. Results by question complexity

Each hop group contains 50 unique questions evaluated under four distractor conditions.

| Hops | Answer F1 | Exact Match | Support Recall | Full Evidence | Avg. Tokens |
|---|---:|---:|---:|---:|---:|
| 2-hop | **53.58%** | 45.00% | 78.00% | 59.00% | 696 |
| 3-hop | 45.41% | 30.00% | 69.33% | 34.50% | 758 |
| 4-hop | 29.63% | 23.50% | 55.50% | 13.00% | 751 |

Performance consistently decreases as question complexity increases across the four primary metrics.

---

## 4. Complete 3 × 4 experimental breakdown

Each cell represents 50 evaluation instances.

### Answer F1

| Hops | 5 distractors | 25 distractors | 50 distractors | 100 distractors |
|---|---:|---:|---:|---:|
| 2-hop | 74.33% | 48.48% | 47.11% | 44.40% |
| 3-hop | 65.97% | 49.77% | 38.22% | 27.70% |
| 4-hop | 52.99% | 32.89% | 21.56% | **11.08%** |

### Exact Match

| Hops | 5 | 25 | 50 | 100 |
|---|---:|---:|---:|---:|
| 2-hop | 66% | 42% | 36% | 36% |
| 3-hop | 46% | 34% | 24% | 16% |
| 4-hop | 44% | 28% | 16% | **6%** |

### Supporting-passage recall

| Hops | 5 | 25 | 50 | 100 |
|---|---:|---:|---:|---:|
| 2-hop | 96.00% | 77.00% | 72.00% | 67.00% |
| 3-hop | 92.67% | 70.67% | 61.33% | 52.67% |
| 4-hop | 83.50% | 57.00% | 45.50% | 36.00% |

### Full evidence retrieval rate

| Hops | 5 | 25 | 50 | 100 |
|---|---:|---:|---:|---:|
| 2-hop | 92% | 54% | 48% | 42% |
| 3-hop | 80% | 28% | 16% | 14% |
| 4-hop | 42% | 4% | 2% | 4% |

### Average token consumption

| Hops | 5 | 25 | 50 | 100 |
|---|---:|---:|---:|---:|
| 2-hop | 707.70 | 685.68 | 683.58 | 708.96 |
| 3-hop | 747.94 | 765.76 | 778.86 | 737.92 |
| 4-hop | 749.98 | 772.78 | 763.66 | 718.58 |

### Mean method time in seconds including retries

| Hops | 5 | 25 | 50 | 100 |
|---|---:|---:|---:|---:|
| 2-hop | 0.732 | 0.780 | 0.702 | 0.754 |
| 3-hop | 0.859 | 1.031 | 0.957 | 0.738 |
| 4-hop | 1.237 | 1.022 | 1.606 | 1.184 |

### Generation attempts per completed instance including retries

| Hops | 5 | 25 | 50 | 100 |
|---|---:|---:|---:|---:|
| 2-hop | 1.000 | 1.000 | 1.000 | 1.040 |
| 3-hop | 1.060 | 1.160 | 1.060 | 1.020 |
| 4-hop | 1.340 | 1.100 | 1.540 | 1.300 |

All 12 experimental cells had a 100% final completion rate and zero observed budget violations.

Additional metrics, including retry-inclusive consumption and API error statistics, are available in the [complete metrics CSV](results/single_rag_share/metrics.csv).

---

## 5. Paired bootstrap 95% confidence intervals

I performed 10,000 bootstrap resamples using seed 42, resampling unique question IDs and preserving the pairing between the 5- and 100-distractor conditions.

Changes are calculated as performance at 100 distractors minus performance at 5 distractors.

| Metric | Change | 95% confidence interval |
|---|---:|---:|
| Answer F1 | **−36.70 pp** | [−43.93, −29.65] |
| Exact Match | −32.67 pp | [−40.00, −25.33] |
| Supporting recall | −38.83 pp | [−43.56, −34.11] |
| Full evidence retrieval | −51.33 pp | [−59.33, −43.33] |
| Total tokens | −13.39 | [−42.98, +15.96] |
| Latency including retries | −0.050 | [−0.308, +0.172] |
| Generation attempts including retries | −0.013 | [−0.213, +0.160] |

All four answer-quality and retrieval confidence intervals exclude zero. The intervals for total tokens, latency and generation attempts include zero.

### Answer F1 degradation by hop count

| Hops | F1 decrease | 95% CI for change |
|---|---:|---:|
| 2-hop | 29.93 pp | [−42.64, −18.01] |
| 3-hop | 38.27 pp | [−50.36, −26.16] |
| 4-hop | 41.91 pp | [−54.50, −29.63] |

Four-hop questions exhibited the largest observed degradation. A separate interaction test would be necessary to establish whether the differences in degradation between hop groups are statistically significant.

---

## 6. Answer quality conditional on supporting evidence

This is one of the strongest findings from the experiment.

| Metric | Complete evidence | Incomplete evidence |
|---|---:|---:|
| Instances | 213 | 387 |
| **Mean Answer F1** | **71.32%** | **27.22%** |
| Exact Match | 55.87% | 20.16% |
| Exact answers | 119 | 78 |
| Partial F1 answers | 58 | 70 |
| Zero F1 answers | 36 | 239 |

```text
Complete evidence    █████████████████████████████  71.32%
Incomplete evidence  ███████████                    27.22%
```

The observed difference is **44.10 percentage points in Answer F1**.

Of the 275 instances receiving zero Answer F1, 239 had incomplete supporting evidence, representing **86.91% of zero-F1 outcomes**.

This suggests a substantial retrieval bottleneck. However, complete and incomplete retrieval groups may differ in question difficulty, so this association alone does not establish causation.

---

## 7. Representative qualitative failure cases

### Example 1 — Successful retrieval and generation

**2-hop · 5 distractors**

> Who was married to the star of No Escape?

- Gold answer — John Profumo
- Predicted answer — John Profumo
- Answer F1 — 100%
- Supporting recall — 100%

Retrieved passages:

1. **No Escape (1936 film)**
2. Black Death
3. Tim Credeur
4. **David Profumo**
5. Ypsilanti Courier

The film passage identifies Valerie Hobson, while the David Profumo passage identifies her husband.

### Example 2 — Same question, failed retrieval at higher noise

**2-hop · 100 distractors**

> Who was married to the star of No Escape?

- Gold answer — John Profumo
- Predicted answer — Valerie Hobson
- Answer F1 — 0%
- Supporting recall — 50%

Retrieved passages:

1. **No Escape (1936 film)**
2. Escape from L.A.
3. Margareta von Ascheberg
4. RRAT J1819-1458
5. Black Death

The passage identifying the husband disappeared from the top five. Gemini returned the actress instead of her spouse.

**This paired example is particularly suitable for the research paper** because the original question and supporting corpus remained fixed while additional distractors displaced relevant evidence.

### Example 3 — Correct answer despite incomplete evidence

**3-hop · 25 distractors**

> What is the abbreviated form of the name of the country where Alfred Kurella hails from?

- Gold answer — GDR
- Predicted answer — GDR
- Answer F1 — 100%
- Supporting recall — 33.33%

Gemini retrieved Alfred Kurella's biography, which mentioned East Germany, but missed the two other annotated passages.

The prediction demonstrates that complete annotated retrieval is not always necessary for a correct answer.

### Example 4 — Generation failure despite complete evidence

**2-hop · 5 distractors**

> What is the name for the mouth of the watercourse of the body of water by Rotterdam Centrum?

- Gold answer — Het Scheur
- Predicted answer — Nieuwe Waterweg
- Answer F1 — 0%
- Supporting recall — 100%

Both supporting passages were retrieved. The relevant passage mentions both Het Scheur and its continuation, Nieuwe Waterweg.

The model selected a related geographical entity, illustrating a potential interpretation or reasoning failure after successful retrieval.

### Example 5 — Evaluation formatting penalty

**3-hop · 5 distractors**

> How many times did the plague occur where the creator of The Entombment died?

- Gold answer — 22
- Predicted answer — 22 times
- Answer F1 — 66.67%
- Supporting recall — 100%

The predicted quantity is correct, but the additional word reduces token-level F1 and prevents exact matching.

### Example 6 — Potential dataset annotation issue

**2-hop · 5 distractors**

> Which country is the Desert Forest Golf Club located in?

- Gold answer — Maricopa County
- Predicted answer — United States
- Answer F1 — 0%
- Supporting recall — 100%

The question asks for a country, while the reference supplies a county. The retrieved passage contains both.

I retained the original reference and evaluation score to preserve the methodology. This is a useful limitation to discuss in the paper.

Full passage text is excluded from the shared package.

---

## 8. Token usage, cost and API reliability

| Statistic | Result |
|---|---:|
| Input tokens | 433,349 |
| Output tokens | 7,721 |
| **Total reported tokens** | **441,070** |
| Average tokens per run | 735.12 |
| Maximum tokens in a completed run | 1,652 |
| Average budget utilization | 9.19% |
| Successful generations | 600 |
| Generation attempts including all retries | 681 |
| Token-count requests including retries | 619 |
| HTTP 429 responses | 79 |
| HTTP 503 responses | 2 |
| Unresolved failures | 0 |
| Observed budget violations | 0 |

### Retry accounting

The 600 successful method invocations contain 600 successful generations and 28 rejected attempts. Their `num_calls` fields sum to 628, giving 1.047 attempts per successful invocation (previously shown as 1.05). The request log also records 17 earlier invocations with three HTTP 429 responses each and two invocations with one HTTP 503 each. Those 53 attempts bring the total to **681 / 600 = 1.135 generation attempts per completed instance**. Count-token requests are separate. The logs overlap, so summing both would double count successes.

The tables and intervals above use `all_generation_attempts` and `all_method_seconds`. Mean method time is 0.967 seconds across all invocations per instance, versus 0.864 seconds for successful invocations alone. Both exclude process startup, external pacing, cooldowns and the overnight pause. No predictions or quality scores changed.

### API expenditure

| Category | Cost |
|---|---:|
| Reported input usage | $0.13000 |
| Reported output usage | $0.01930 |
| **Total reported usage cost** | **$0.14931** |
| Conservative reserve for two HTTP 503 attempts | $0.04000 |
| Total including reserves | $0.18931 |
| Authorized maximum | $0.50 |

The experiment remained comfortably within budget.

Two HTTP 503 responses did not report token usage. I reserved the maximum theoretical cost of 8,000 tokens at the output rate for each attempt. Both instances subsequently succeeded.

Actual account charges may be lower because of free-tier allowances.

---

## 9. Final verification

| Validation | Status |
|---|---|
| 600 unique completed instances | ✅ |
| 150 unique questions | ✅ |
| 50 questions per hop count | ✅ |
| 150 instances per distractor condition | ✅ |
| Original 471 checkpoint predictions preserved | ✅ |
| Frozen dataset checksums unchanged | ✅ |
| No duplicate completed predictions | ✅ |
| Independent BM25 ranking verification | ✅ |
| Independent answer normalization verification | ✅ |
| Independent F1 and Exact Match verification | ✅ |
| Supporting-passage recall verification | ✅ |
| Provider token accounting | ✅ |
| All 12 experimental cells complete | ✅ |
| 10,000 paired bootstrap resamples | ✅ |
| All 21 unit tests passed | ✅ |
| Methodology unchanged | ✅ |
| Other methods untouched | ✅ |

---

## 10. Main findings for the research paper

The single-pass RAG baseline establishes four important findings for the eventual comparison:

1. **Single-pass RAG is sensitive to increasing corpus noise.** Answer F1 decreased from 64.43% to 27.73%, with a paired 95% confidence interval for the change excluding zero.

2. **Higher-hop questions exhibit greater observed degradation.** Four-hop Answer F1 fell to just 11.08% at 100 distractors.

3. **Evidence retrieval is strongly associated with answer quality.** Complete supporting evidence corresponded to 71.32% Answer F1, compared with 27.22% when evidence was incomplete.

4. **Single-pass RAG is inexpensive but uses only a small portion of the available inference budget.** Its average consumption was approximately 9.19% of the shared 8,000-token allowance.

The remaining research question is whether iterative retrieval and recursive inference can use their additional computational flexibility to recover missing evidence and reduce performance degradation under the same maximum budget.
