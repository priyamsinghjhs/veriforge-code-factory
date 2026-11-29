"""Cheap, dependency-free novelty scoring so generated tasks are meaningfully different."""
import re
from typing import Iterable, List

_STOP = {
    "the", "a", "an", "to", "of", "and", "or", "in", "on", "for", "is", "are", "be",
    "with", "that", "this", "it", "as", "by", "when", "should", "must", "add", "new",
}


def _tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in _STOP and len(w) > 2}


def spec_fingerprint(spec: dict) -> set:
    parts = [spec.get("title", ""), spec.get("category", ""), spec.get("problem_statement", "")]
    parts += [c.get("description", "") for c in spec.get("acceptance_criteria", [])]
    return _tokens(" ".join(parts))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 0.0


def novelty_score(spec: dict, previous_specs: Iterable[dict]) -> float:
    """1.0 = nothing like prior tasks; 0.0 = duplicate of one."""
    fp = spec_fingerprint(spec)
    worst = max((jaccard(fp, spec_fingerprint(p)) for p in previous_specs), default=0.0)
    return round(1.0 - worst, 4)


def pairwise_diversity(specs: List[dict]) -> float:
    """Mean (1 - similarity) over all spec pairs; used in the evidence report."""
    fps = [spec_fingerprint(s) for s in specs]
    pairs = [(i, j) for i in range(len(fps)) for j in range(i + 1, len(fps))]
    if not pairs:
        return 1.0
    return round(sum(1 - jaccard(fps[i], fps[j]) for i, j in pairs) / len(pairs), 4)
