# Recursive language models under increasing corpus noise

## Data and methods

We evaluated 150 distinct questions from MuSiQue-Ans v1.0 development data, with 50 each requiring two, three, or four hops (seed 42). The frozen inputs and labels match the single-pass RAG experiment. Each question retained its annotated supports under four nested distractor conditions (5, 25, 50, and 100), yielding 600 paired instances; pilot questions were excluded. No labels were supplied to the method.

Our project adaptation uses `rlms==0.1.4` with Gemini 3.5 Flash-Lite, minimal thinking, temperature 1.0, and at most 512 output tokens per call. Candidate passages reside in isolated Python; generated code can search locally and expose tracked excerpts, with recursive calls supported to depth 2 and at most 8 iterations per invocation. Root, child, and final calls share 8,000 total input-plus-output tokens. Budget recovery uses previously exposed source spans. Local scans do not count as model exposure. The logs do not distinguish root and child calls, so they do not establish recursion frequency.

All 600 terminal outcomes are included, with failed or blank answers scored zero. We report answer F1, exact match, supporting-passage exposure recall, and the rate of accessing every annotated support ID. Paired 95% percentile intervals use 10,000 question-ID resamples with replacement (seed 42), preserving the 5-versus-100 pairing.

## Findings

Overall answer F1 was 42.03%, exact match 33.50%, and supporting recall 68.76%. F1 changed from 46.46% at 5 distractors to 35.36% at 100: -11.10 percentage points (95% CI [-17.44, -4.83]). The 25-distractor mean was 47.35%, so the decline was not monotonic across all four conditions. Mean F1 was 60.19%, 42.48%, and 23.40% for two-, three-, and four-hop groups respectively.

All support IDs were accessed in 219 instances; F1 averaged 72.27% in that group versus 24.64% in the other 381. There were 577 nonempty `ok` outcomes, 13 budget refusals, and 10 errors. All provider usage was known, with no observed token overruns. Mean usage was 6,146.83 tokens and 5.085 generation calls per instance, including failed runs.

## Limitations and comparison

Single-pass RAG's published overall F1 is 42.87%, versus RLM's 42.03%. Its 5-to-100 decline is 36.70 points, versus RLM's 11.10, but its low-noise F1 starts higher (64.43% versus 46.46%). RLM consumes about 8.36 times as many reported tokens per instance. These are descriptive comparisons, not a paired cross-method significance test or evidence of overall superiority.

Access to every supporting ID can reflect partial excerpts and does not guarantee all necessary facts reached the model. Conditional accuracy is associative, not causal. The results concern this model, prompt, SDK adaptation, and budget; they do not establish a general RLM advantage or isolate recursion's contribution. Each condition was generated once, so bootstrap intervals capture question-sampling variation rather than repeated-generation variability. Implementation errors, strict reference matching, and potentially incomplete supporting evidence also affect scores; no labels or failed outcomes were changed after evaluation.
