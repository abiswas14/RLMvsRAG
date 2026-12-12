# RLM vs. RAG Under Increasing Context Noise

**CS 4650 · Georgia Institute of Technology**  
Aalif Biswas, Brandon Nunez, Ifaz Howlader

How does adding irrelevant passages affect multi-hop question answering when single-pass RAG, iterative RAG, and a recursive language model (RLM) share the same token budget?

The proposal pilot tested single-pass RAG on five two-hop questions. This repository defines the plan for the larger comparison. The modules below are planned work.

## Getting started

Use Python 3.11. From the repository root on macOS or Linux, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

On Windows PowerShell, use `py -3.11 -m venv .venv` and `.venv\Scripts\Activate.ps1`, then run the same two pip commands.

Add `.env`, `.venv/`, and `__pycache__/` to `.gitignore` before creating a local `.env`. Each teammate should use their own [Gemini API key](https://aistudio.google.com/apikey). Commit only a blank key in `.env.example`.

```dotenv
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash-lite
```

Dataset preparation and BM25 retrieval can run without an API key. The shared client will load the local settings with `python-dotenv`.

## Parallel development

Create each branch from the shared starting commit on `main`. Open a pull request when the method works on the sample.

| Branch | Files | First deliverable |
| --- | --- | --- |
| `single-rag` (Aalif) | `prepare_dataset.py`, `data/sample.json`, `methods/single_rag.py` | Share two sample questions, then implement BM25 top-five retrieval and one answer call. |
| `iterative-rag` | `methods/iterative_rag.py` | Use evidence from earlier BM25 results to generate follow-up queries. Stop when ready to answer or at the agreed limit. |
| `rlm` | `methods/rlm.py` | Inspect passages in an isolated Python environment and use recursive calls on selected excerpts. Bound recursion depth and execution time. |

Agree on one owner for each shared module before coding. All methods use `llm_client.py` for model calls and token accounting. The runner in `run_experiments.py` supplies inputs and saves results. Only `evaluate.py` needs access to gold labels.

## Shared method interface

Each method exports the same function. The example below is a synthetic fixture for local development.

```python
def answer_question(question: str, passages: list[dict], token_budget: int = 8000) -> dict:
    ...
```

```json
{
  "question": "Where was the author of The Glass Shore born?",
  "passages": [
    {"id": "p1", "title": "The Glass Shore", "text": "Mira Lane wrote The Glass Shore."},
    {"id": "p2", "title": "River Glass", "text": "River Glass is set in Dublin."},
    {"id": "p3", "title": "Mira Lane", "text": "Mira Lane was born in Lima."}
  ]
}
```

Example return value with illustrative usage counts

```json
{
  "answer": "Lima",
  "accessed_passages": ["p1", "p3"],
  "total_tokens": 320,
  "num_calls": 1,
  "latency": 1.2,
  "status": "ok"
}
```

- Return a short answer and unique passage IDs whose text reached any model call, including recursive calls. Searching an index or scanning text in Python alone does not count.
- Measure elapsed wall time in seconds. Sum token usage and model calls across the entire question, including repeated prompts and subcalls.
- Use `ok`, `budget_exhausted`, or `error` for status. Keep failed runs in the logs. Return an empty answer if none was produced.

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
2. Use the first 5, 25, 50, or 100 passages from the same shuffled distractor pool. Mix in the supporting passages and save the resulting order once per condition. Give all methods identical inputs and opaque passage IDs.
3. Pilot all three methods on a separate small sample. Check that calls share one budget, reserve room for the final answer, and record any overruns. Confirm cost and runtime before the full run.
4. Save one JSONL record per run under `results/`. Include the question ID, hop count, distractor count, method, model, seed, and returned fields. Keep reference answers, aliases, and supporting IDs in a separate evaluation file keyed by question ID.

## Evaluation

Compare each method's change in mean answer F1 from 5 to 100 distractors on the same questions. Use paired bootstrap intervals by resampling question IDs together across methods and conditions.

Also report normalized exact match, supporting-passage recall (fraction of gold passage IDs accessed), actual token usage, and failure rates. Check how often a method answers incorrectly despite accessing all supporting passages. Review examples by hop count to identify where the methods struggle.

## References

- [MuSiQue: Multihop Questions via Single-hop Question Composition](https://aclanthology.org/2022.tacl-1.31/)
- [Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](https://aclanthology.org/2023.acl-long.557/)
- [Recursive Language Models](https://arxiv.org/abs/2512.24601)
