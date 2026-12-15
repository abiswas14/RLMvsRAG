# Single-pass retrieval under increasing corpus noise

## Data and methods

We sampled 150 distinct answerable questions from the [MuSiQue-Ans v1.0 development split](https://github.com/StonyBrookNLP/musique), with 50 questions each requiring two, three or four hops (seed 42). For each question, we retained all annotated supporting passages and constructed a pool of 100 distractors from the original negatives and other development examples. We removed normalized duplicates, excluded support titles and screened distractors for reference answers, aliases and intermediate answers. We drew nested subsets of 5, 25, 50 and 100 distractors and filtered a single shuffled passage order to preserve the relative positions of shared passages. This yielded 600 paired instances. A separate nine-question pilot was excluded.

For each instance, BM25Okapi ranked passage titles and text using the original question. We provided the five highest-ranked passages to Gemini 3.5 Flash-Lite for one concise answer (minimal thinking, temperature 1.0, maximum 512 output tokens, 8,000 cumulative tokens per instance). The method received no evaluation labels. We measured normalized token F1 and exact match against the best accepted reference, supporting-passage recall and the fraction of instances with all annotated supports retrieved. We calculated paired 95% percentile intervals for changes from 5 to 100 distractors by resampling 150 question IDs with replacement 10,000 times (seed 42).

## Findings

Mean answer F1 fell from 64.43% to 27.73%, a change of −36.70 percentage points (95% CI −43.93 to −29.65). Supporting recall fell from 90.72% to 51.89%, and complete retrieval fell from 71.33% to 20.00%. Four-hop questions showed the largest observed F1 decline (41.91 points), compared with 29.93 points for two-hop questions. Across conditions, F1 averaged 71.32% with complete retrieval (213 instances) and 27.22% with incomplete retrieval (387 instances). Completed runs used 735 reported tokens on average. Including retries, 681 generation attempts yielded 600 predictions (1.135 attempts per instance).

## Limitations

Changing the candidate pool measures corpus noise. The model still sees at most five passages, which leaves less room for irrelevant evidence on four-hop questions. Random supplemental negatives and lexical filtering may reduce distractor difficulty. Retrieval completeness correlates with question difficulty, so the conditional F1 difference does not establish causality. Strict reference matching can penalize equivalent wording. The intervals capture sampling variation across questions, not repeated generations, and the observed differences between hop groups require an interaction test.
