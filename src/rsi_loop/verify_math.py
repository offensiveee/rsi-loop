"""Self-consistency check for arithmetic solutions.

No external answer key is used. A problem is kept when a single numeric
answer is shared by at least `min_votes` samples and that count is strictly
higher than every other answer.
"""

from __future__ import annotations

from collections import Counter

from rsi_loop.parsing import extract_answer


def majority_answer(texts: list[str], min_votes: int) -> str | None:
    answers = [extract_answer(text) for text in texts]
    parsed = [answer for answer in answers if answer is not None]
    if not parsed:
        return None
    counts = Counter(parsed)
    ranking = counts.most_common()
    winner, votes = ranking[0]
    if votes < min_votes:
        return None
    if len(ranking) > 1 and ranking[1][1] == votes:
        return None
    return winner


def agreeing_completions(texts: list[str], answer: str, limit: int) -> list[str]:
    kept: list[str] = []
    seen: set[str] = set()
    for text in texts:
        if extract_answer(text) != answer:
            continue
        cleaned = text.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        kept.append(cleaned)
        if len(kept) >= limit:
            break
    return kept
