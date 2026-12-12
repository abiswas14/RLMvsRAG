"""Phase 0 stub for rlm."""


def answer_question(question: str, passages: list[dict], token_budget: int = 8000) -> dict:
    """Answer one question using ordered {id, title, text} passages only.

    Share one GeminiRun across all calls within token_budget. Return its result
    with answer, accessed_passages, total_tokens, num_calls, latency and status
    (ok, budget_exhausted or error). Never accept evaluation labels here.
    """
    raise NotImplementedError("rlm is not implemented yet")
