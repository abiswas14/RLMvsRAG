# Reproduce the iterative RAG tables

Run `python3 analyze_iterative_rag.py` in this folder with Python 3.12 or later. Only the standard library is required. Check the distributed files with `shasum -a 256 -c SHA256SUMS`.

The script uses scored predictions from iterative_rag_evaluation_42.jsonl and the ID and F1 columns from the single_rag_share and rlm_share predictions at 559d5c1 and ac0cd60 respectively. No API key or dataset is required. Recomputing individual scores requires the separate frozen labels. config.json records the evaluation fingerprints.

metrics.csv groups iterative runs by hop count and distractors. conditional.csv splits them by full supporting exposure. comparison.csv gives mean F1 by method and condition. bootstrap.csv gives paired differences and 95% intervals in fractional units. Multiply differences by 100 for percentage points.
