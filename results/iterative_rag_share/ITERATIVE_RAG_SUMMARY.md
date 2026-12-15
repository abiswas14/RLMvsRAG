# Iterative retrieval under increasing corpus noise

Iterative RAG achieved the highest mean answer F1 at all four noise levels. At 100 distractors it scored 49.95%, compared with 35.36% for RLM and 27.73% for single-pass RAG. RLM had the smallest decline from 5 to 100 distractors, starting from a lower score.

We evaluated 150 MuSiQue-Ans v1.0 development questions, 50 each with two, three and four hops. Each question appeared with 5, 25, 50 and 100 nested distractors. The nine pilot questions were excluded. The same Gemini 3.5 Flash-Lite session shared an 8,000-token allowance across query generation and answering within each instance. Each of up to four BM25 searches added two unseen passages when available. Gemini could stop early or request another search using accumulated evidence.

All 600 instances returned answers. Overall F1 was 58.65%, exact match was 47.83% and supporting-passage recall was 82.25%. Mean usage was 2,112 tokens across 3.40 generation calls. F1 fell by 21.70 percentage points from 5 to 100 distractors (paired 95% bootstrap interval for the decline 14.84–28.79 points). Four-hop questions showed the largest decline, from 66.50% to 33.88%.

The comparison reflects the full methods. Iterative retrieval could expose up to eight passages versus five for single-pass retrieval, and actual token use differed. The experiment cannot isolate the effect of query reformulation alone.
