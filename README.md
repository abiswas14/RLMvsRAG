# RLM vs. RAG Under Increasing Context Noise

**CS 4650 · Georgia Institute of Technology**  
Aalif Biswas, Brandon Nunez, Ifaz Howlader

How does adding irrelevant passages affect multi-hop question answering when single-pass RAG, iterative RAG, and a recursive language model (RLM) share the same token budget?

**Phase 2** provides a reproducible dataset builder, offline fixtures, BM25, scoring and a shared Gemini client. Single-pass RAG, Iterative RAG and RLM are implemented. The proposal pilot used only five two-hop questions. Its implementation is absent here. This project varies candidate corpus noise. The number of tokens that actually reaches the model can differ by method.
## Single-pass RAG results

[Full results](SINGLE_RAG_RESULTS.md) · [Technical summary](SINGLE_RAG_SUMMARY.md) · [Sanitized ZIP](results/single_rag_share.zip) · [Reproduce offline](#reproduce-the-single-pass-results-offline)

Across 600 instances, mean answer F1 fell from 64.43% at 5 distractors to 27.73% at 100. The paired 95% bootstrap interval for the decrease was 29.65 to 43.93 percentage points.

## Setup

Use Python 3.11 from the repository root. On macOS or Linux run

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

On Windows PowerShell use `py -3.11 -m venv .venv311` and `.venv311\Scripts\Activate.ps1`, then run the same pip and unittest commands. The binary wheel requirement avoids a local Rust build for cryptography.

No key is needed for tests, scoring or retrieval. Only for a later live pilot, copy `.env.example` to `.env` and set your own [Gemini API key](https://aistudio.google.com/apikey). Shell variables take precedence. Keep secrets local. The first real `generate` can incur charges.

## Working in parallel

Once the shared commit lands on main, start from updated main with `git switch -c BRANCH` or merge main into your existing branch. Add method-specific tests using a mocked client and open a PR against main. Coordinate changes to shared interfaces first.

| Branch | Work after Phase 0 |
| --- | --- |
| `single-rag` (Aalif) | Maintain `prepare_dataset.py` and saved conditions. In `methods/single_rag.py`, rank the original question, select five passages and make one final call. |
| `iterative-rag` | In `methods/iterative_rag.py`, reuse one BM25 index, generate follow-up queries from previous evidence, bound iterations and save budget for a final call. |
| `rlm` | In `methods/rlm.py`, isolate Python execution, limit time and depth, and pass the same run to every child. Serialize model requests. Never expose keys, files or labels to generated code. |

The iterative and recursive methods are project adaptations of the cited work. The shared runner supports all three interfaces; the RLM evaluation results are linked below.

### RLM

`methods/rlm.py` combines the QA entry point and `rlms==0.1.4` integration using
one `GeminiRun` for root, child, and final calls under the 8,000-token budget.
The SDK runs at depth 2 with at most 8 iterations per invocation; budget recovery
retains observed excerpts and shortens them only when the final prompt will not fit.
`rlm_runtime.py` isolates Python in network-disabled Docker containers without host
mounts or keys, with 10-second code limits and a 120-second deadline including the
final call. It requires the POSIX main thread, Docker and a local `python:3.11-slim` image.
`rlm_tracking.py` tracks source spans through truncation using `excerpt`/`compose`/`show`;
root `show(context)` describes the corpus structure without listing passages.
Invalid displays receive safe correction feedback; untracked model inputs are rejected.
Local scans, ID lists and model paraphrases do not count as source exposure; the frozen evaluation retains all successful and failed runs.

Verify offline with `python -m unittest discover -s tests -p 'test_rlm*.py' -v`.
Opt into Docker isolation checks with `RLM_DOCKER_TESTS=1` before that command;
all model responses are mocked and no API key is needed.
The shared runner supports all three interfaces. Iterative RAG completed all 600 evaluation instances. See [results](ITERATIVE_RAG_RESULTS.md), [summary](ITERATIVE_RAG_SUMMARY.md) and [offline analysis](results/iterative_rag_share/README.md).

## Iterative RAG

The original question starts a maximum of four BM25 searches on one index.
Each adds up to two unseen passages. Gemini sees the accumulated evidence
and returns a follow-up query or STOP. Repeated queries, exhausted passages
and the final token reserve also end the search. The final prompt lists the
top hit from each round before the second hits. If token counting rejects it,
the method drops one passage from the end at a time down to one remaining hit.
Only successful model responses contribute to passage exposure.

Run the offline tests with `python -m unittest discover -s tests -p test_iterative_rag.py`.

## Generate the evaluation dataset

With Python 3.11 and the environment activated, run `python prepare_dataset.py`.
The first run caches the [authors’ MuSiQue v1.0 archive](https://github.com/StonyBrookNLP/musique/blob/main/download_data.sh)
in `data/raw/`. The script checks the labeled MuSiQue-Ans dev member against its pinned
SHA-256, verifies support flags against decomposition indices, and samples 50 distinct
questions per hop count (2, 3, 4) with seed 42. Keep both raw and generated data local.

For each question, keep all original supporting passages. Deduplicate distractors by
normalized text, exclude support titles and reject normalized whole-phrase matches
for the answer, aliases or intermediate answers in the title or body. Supplement the
eligible local negatives with randomly sampled unique development negatives to reach
100. This lexical filter can miss paraphrases and remove challenging distractors.

Shuffle the mixed pool once to define membership by prefixes of 5, 25, 50 and 100.
Separately shuffle all supports and 100 negatives into **one master order**. Filter it
to the supports plus each prefix. Shared passages retain their relative order, though
absolute positions can shift. The seed stream skips the draws formerly used for
smaller shuffles to preserve all original candidate sets and the 100-distractor order.

Generation runs twice, compares outputs and validates the saved files, including
ordered nesting, label separation, support content and counts. Join the 600 inputs
to labels by `id`. Group repeated conditions using the label's `question_id`.
Pass only `question` and `passages` to each method. Verify with
`shasum -a 256 data/generated/*.json` on macOS or `sha256sum data/generated/*.json` on Linux.

```text
deff8d90766bffc62562ff2b7e4356a420b737dc37e545adc10d96e3f414583a  data/generated/inputs.json
9ad97c6c76d23b9e2a99e5b44bcabc068f28d4ce1061efd0eb360f1a04909503  data/generated/labels.json
```

## Input and retrieval

`data/sample.json` is a list of three fictional examples with six passages each. The evaluator joins `data/sample_labels.json` by question ID. Labels contain `hops`, `answer`, `answer_aliases` and `supporting_ids`. Never pass labels, decompositions, hop counts or whole evaluation records to a method.

Try this offline from the repository root in Python.

```python
import json
from pathlib import Path
from retriever import BM25Retriever

examples = json.loads(Path("data/sample.json").read_text())
row = examples[0]
index = BM25Retriever(row["passages"])
hits = index.retrieve(row["question"], k=5)
print([p["id"] for p in hits])
```

Build one index per ordered candidate set. BM25Okapi uses case-folded Unicode word tokens from title and text, the same tokenizer for queries, and input order for ties. It returns up to k original passage dictionaries. Treat them as read-only.

## Single-pass RAG and offline retrieval

After preparation, run `python evaluate_retrieval.py` to validate the data and
rank all 600 instances using only the original question. The script prints mean
per-instance supporting recall and full coverage by hop and distractor count.
It writes ordered top-five IDs and missed support IDs to the ignored
`results/bm25_top5.jsonl`. It never calls Gemini. Full coverage means every
annotated support is in the top five. These statistics measure retrieval only.

`methods.single_rag.answer_question` uses the same ranking and sends the five
titles and texts in rank order for one final answer. This method requires a key
and may incur charges. Its result includes `retrieved_passages` even when the
budget prevents generation. Only `accessed_passages` counts for model exposure.

## Experiment runner

Run `python prepare_dataset.py` first. Commands default to planning only and do
not load an API client. The following dry runs prepare the pilot and preview a
filtered subset of the full evaluation respectively.

```bash
python run_experiments.py --method single_rag --pilot --seed 42
python run_experiments.py --method single_rag --hops 2 3 --distractors 5 100 --questions 6
```

The pilot samples three questions per hop from development questions outside
the frozen evaluation, excluding normalized duplicates. It reuses the same
passage construction and validation. Files are regenerated deterministically
in `data/generated/pilot-42/`. All methods share these nine questions across
all four conditions. Without `--pilot`, the runner uses the frozen evaluation.
`--questions` limits total unique questions across selected hops, balanced
round-robin with seed-based tie breaking. It keeps all selected conditions per question.
Choose `single_rag`, `iterative_rag` or `rlm` once the respective method works.

**Paid execution requires an explicit opt-in.** Only after checking the plan,
API key and model, append `--execute` to the same command. For the pilot this
writes `results/single_rag_pilot_42.jsonl`. Use one writer per file. Override
with `--output path.jsonl`. Rerun the same command to resume. Each completed
attempt is flushed and synced immediately. A partially written last line can
be discarded on resume. An interruption before persistence can require a
repeat request. Model, method, seed, code or dataset fingerprint mismatches
require a different log. Review error records before adding `--retry-errors`,
which appends new attempts only for errors. Successful and budget-exhausted
instances remain terminal. Summaries use the latest attempt per selected instance.
`answer` is the prediction, `num_calls` counts generation attempts within that invocation and
`count_requests` records token-count requests. Worker startup is excluded from
the method's reported latency.

Only the parent joins labels and scores results. Each method runs in a fresh
interpreter with just the question, allowlisted passages and 8,000-token cap.
The worker blocks Python file opens under `data/`. On macOS it also uses
`sandbox-exec` to deny directory reads. A Python audit hook alone is not a
security sandbox. Keep generated RLM code in its own isolated environment
without dataset mounts or credentials.

## Method contract

Each method exports exactly

```python
def answer_question(question: str, passages: list[dict], token_budget: int = 8000) -> dict:
    ...
```

Pass only the question string and ordered passages with string fields `id`, `title`, `text`. Start `run = GeminiRun(token_budget)` at method entry, before retrieval. Use `from llm_client import GeminiRun, RunError, BudgetExhausted`. Never create another run for a subcall.

| Shared call | Meaning |
| --- | --- |
| `run.generate(prompt, passage_ids=ids, final=False) -> str` | Intermediate or child call. Supply the complete text, including any environment output or repeated evidence. |
| `run.generate(prompt, passage_ids=ids, final=True) -> str` | Root final answer. The wrapper appends the shared concise-answer instruction and releases the reserve. |
| `run.remaining` | Remaining allowance including the final reserve. |
| `run.result(answer) -> dict` | Return this immediately after the final answer. |
| `run.result() -> dict` | Return this on `RunError`. After an intermediate `BudgetExhausted`, a smaller final prompt may still fit. Catch that subclass first if attempting recovery. |

Pass the IDs of **every passage whose content reaches the model** in each prompt, including excerpts, repeated text and recursive calls. Use an empty list for a prompt without passages. The client unions IDs from calls with responses. Local searches, programmatic scans, rejected prompts and mere ID lists do not count. Access measures exposure, not whether the model used the evidence.

Required result fields are `answer` (string), `accessed_passages` (unique IDs), `total_tokens` (integer or null if unknown), `num_calls` (generation attempts including retries within that invocation), `latency` (elapsed seconds), and `status` (`ok`, `budget_exhausted`, `error`). Preserve all extra fields, including settings, error type, known usage, overrun, count requests and per-attempt metadata.

## Budget and errors

`GeminiRun(token_budget=8000, *, model=None, max_output_tokens=512, final_reserve=1024, client=None)` uses [Gemini 3.5 Flash-Lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite), [minimal thinking](https://ai.google.dev/gemini-api/docs/thinking), one candidate and temperature 1.0. Use the same settings across methods. Inject a mock client for tests.

- [Count tokens](https://ai.google.dev/gemini-api/docs/tokens) on each full prompt and reduce the output cap to fit. Count requests add latency but no generation calls. The intermediate reserve must cover both final input and output. Validate its size in the pilot.
- Sum [provider totals](https://ai.google.dev/api/generate-content) once per response. Input, candidate and thought counts are diagnostics. Record any overrun without clipping and stop. Missing totals or ambiguous generation failures stop the run with unknown total and retain known usage.
- Retry transient count errors and explicit generation rate limits twice with backoff. Treat rate-limit rejections as zero tokens. Do not replay ambiguous generation failures. Use one sequential run per question, method and condition.

## Offline evaluation

After a method returns, score outside the method using the matching label.

```python
from evaluate import evaluate_run, aggregate

labels = json.loads(Path("data/sample_labels.json").read_text())
# result is the method's return value for row
scored = evaluate_run(result, labels[row["id"]])
summary = aggregate([scored])  # supply all scored runs in the comparison group
```

`answer_f1(prediction, reference)` and `exact_match(prediction, reference)` follow the [MuSiQue answer scorer](https://github.com/StonyBrookNLP/musique/blob/main/metrics/answer.py). Lowercase, remove ASCII punctuation and English articles, then collapse whitespace. F1 counts repeated tokens. Take the best score per metric over the answer and aliases. Our `supporting_recall(accessed, supporting)` measures the fraction of unique gold IDs exposed, distinct from official supporting-fact prediction.

Keep every run. Our primary summary scores failed or blank answers as zero F1 and EM, retains observed recall and costs, and separately reports error, API error, budget exhaustion and missing-answer rates. These flags can overlap. Only the token mean excludes unknown totals, with their count reported. Check infrastructure failures separately before drawing conclusions.

## Experiment plan

| Parameter | Proposed setting |
| --- | --- |
| Data | [MuSiQue-Ans](https://github.com/StonyBrookNLP/musique), labeled development split |
| Questions | 150 total, 50 each with 2, 3, and 4 hops |
| Distractors | 5, 25, 50, and 100 per question |
| Model | Gemini 3.5 Flash-Lite for all generation calls |
| Budget | 8,000 total model tokens per question, method, and condition |
| Scale | 1,800 method runs before retries, with multiple calls possible per run |

1. Use a fixed seed to sample questions. Preserve every supporting passage. Build a deduplicated pool of distractors for each question, supplementing the supplied passages with passages from other examples. Check for accidental answer leakage.
2. Use the first 5, 25, 50, or 100 passages from the same shuffled distractor pool. Filter the master order as described above. Give all methods identical inputs and opaque passage IDs.
3. Pilot all three methods on a separate small sample. Check that calls share one budget, reserve room for the final answer, and record any overruns. Confirm cost and runtime before the full run.
4. Save one JSONL record per run under `results/`. Include the question ID, hop count, distractor count, method, model, seed, and returned fields. Keep reference answers, aliases, and supporting IDs in a separate evaluation file keyed by instance ID.

## Planned analysis

RLM evaluation: [results and verification](RLM_RESULTS.md) · [technical summary](RLM_SUMMARY.md) · [sanitized results package](results/rlm_share.zip).

Compare each method's change in mean answer F1 from 5 to 100 distractors on the same questions. Use paired bootstrap intervals by resampling question IDs together across methods and conditions.

Also report normalized exact match, supporting-passage recall (fraction of gold passage IDs accessed), actual token usage, and failure rates. Check how often a method answers incorrectly despite accessing all supporting passages. Review examples by hop count to identify where the methods struggle.

## References

- [MuSiQue: Multihop Questions via Single-hop Question Composition](https://aclanthology.org/2022.tacl-1.31/)
- [Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](https://aclanthology.org/2023.acl-long.557/)
- [Recursive Language Models](https://arxiv.org/abs/2512.24601)

## Reproduce the single-pass results offline

The [sanitized results](results/single_rag_share/) are included in this checkout. With the project environment active, run the following from the repository root.

```bash
python results/single_rag_share/analyze_single_rag.py
```

The archive includes the script, scored predictions and settings. The command verifies the prediction checksum and rebuilds the aggregate JSON and three CSV tables, including the paired bootstrap intervals. Add `--labels data/generated/labels.json` to independently rescore answers and evidence access using the frozen labels. Neither command calls Gemini.

Use `all_generation_attempts` for comparisons including retries across invocations. The 600 final invocations recorded 628 attempts. Earlier failed invocations added 53 for a total of 681 (1.135 per instance). Token-count requests are separate. The package excludes evaluation labels and passages. Keep all predictions and scores outside the method environment.
