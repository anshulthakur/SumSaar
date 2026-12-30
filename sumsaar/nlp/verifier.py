import logging
import re
from typing import Dict, List, Set, Tuple

import spacy
from fastembed.rerank.cross_encoder import TextCrossEncoder

from sumsaar.settings import RERANKER_MODEL

logger = logging.getLogger(__name__)

ENTITY_LABELS = {
    'GPE',
    'EVENT',
    'LOC',
    'ORG',
    'PERSON',
    'NORP',
    'PRODUCT',
    'MONEY',
}
LOCATION_LABELS = {'GPE', 'LOC'}

_RERANKER = None
_SPACY_NLP = None


def get_reranker() -> TextCrossEncoder:
    """Return a worker-level CPU cross-encoder singleton."""
    global _RERANKER
    if _RERANKER is None:
        logger.info('Loading FastEmbed cross-encoder on CPU: %s', RERANKER_MODEL)
        _RERANKER = TextCrossEncoder(model_name=RERANKER_MODEL)
    return _RERANKER


def get_spacy_nlp():
    """Return a worker-level spaCy NER singleton."""
    global _SPACY_NLP
    if _SPACY_NLP is None:
        try:
            _SPACY_NLP = spacy.load('en_core_web_sm')
        except OSError:
            logger.warning(
                'en_core_web_sm not installed; falling back to blank English pipeline.'
            )
            _SPACY_NLP = spacy.blank('en')
    return _SPACY_NLP


def _normalize_entity(text: str) -> str:
    cleaned = re.sub(r'\s+', ' ', (text or '').strip().lower())
    cleaned = re.sub(r"^(?:the|an|a)\s+", '', cleaned)
    cleaned = re.sub(r"(?:'s|’s)$", '', cleaned)
    return cleaned.strip()


def extract_entities(text: str) -> List[Tuple[str, str]]:
    """Extract deduplicated (entity, entity_type) pairs via spaCy NER."""
    nlp = get_spacy_nlp()
    doc = nlp((text or '')[:4000])
    seen: Set[Tuple[str, str]] = set()
    results: List[Tuple[str, str]] = []
    for ent in doc.ents:
        if ent.label_ in ENTITY_LABELS:
            pair = (_normalize_entity(ent.text), ent.label_)
            if pair[0] and pair not in seen:
                seen.add(pair)
                results.append(pair)
    return results


def _jaccard(set_a: Set[str], set_b: Set[str]) -> float:
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def verify_event_matches_batch(
    incoming_text: str,
    candidate_texts: List[str],
    rerank_threshold: float = 0.0,
    min_entity_jaccard: float = 0.15,
) -> List[Tuple[bool, Dict]]:
    """
    Batched L3 verification gate: extracts incoming entities once, filters location
    conflicts, and runs a single batched cross-encoder rerank over eligible candidates.
    """
    if not candidate_texts:
        return []

    ents_in = extract_entities(incoming_text)
    all_in = {e for e, _ in ents_in}
    locs_in = {e for e, lbl in ents_in if lbl in LOCATION_LABELS}

    results: List[Tuple[bool, Dict] | None] = [None] * len(candidate_texts)
    rerank_indices: List[int] = []
    rerank_docs: List[str] = []
    jaccards: Dict[int, float] = {}
    has_entities_map: Dict[int, bool] = {}
    shared_map: Dict[int, List[str]] = {}

    for idx, cand_text in enumerate(candidate_texts):
        ents_cand = extract_entities(cand_text)
        all_cand = {e for e, _ in ents_cand}
        entity_jaccard = _jaccard(all_in, all_cand)

        locs_cand = {e for e, lbl in ents_cand if lbl in LOCATION_LABELS}
        if locs_in and locs_cand and not (locs_in & locs_cand) and entity_jaccard < 0.20:
            results[idx] = (
                False,
                {
                    'reason': 'location_conflict',
                    'locs_in': sorted(locs_in),
                    'locs_cand': sorted(locs_cand),
                    'entity_jaccard': round(entity_jaccard, 4),
                },
            )
            continue

        rerank_indices.append(idx)
        rerank_docs.append((cand_text or '')[:1000])
        jaccards[idx] = entity_jaccard
        has_entities_map[idx] = bool(all_in and all_cand)
        shared_map[idx] = sorted(all_in & all_cand)

    if rerank_docs:
        reranker = get_reranker()
        scores = list(reranker.rerank((incoming_text or '')[:1000], rerank_docs))
        for idx, score in zip(rerank_indices, scores):
            rerank_score = float(score)
            entity_jaccard = jaccards[idx]
            # Strong cross-encoder matches override noisy/low NER Jaccard (e.g. FAA vs Federal Aviation Administration);
            # borderline scores still require minimum entity overlap when both sides have entities.
            has_entities = has_entities_map[idx]
            passed = rerank_score >= rerank_threshold and (
                rerank_score >= 1.0 or not has_entities or entity_jaccard >= min_entity_jaccard
            )
            results[idx] = (
                passed,
                {
                    'rerank_score': round(rerank_score, 4),
                    'entity_jaccard': round(entity_jaccard, 4),
                    'shared_entities': shared_map[idx],
                },
            )

    return [r if r is not None else (False, {}) for r in results]


def verify_event_match(
    incoming_text: str,
    candidate_text: str,
    rerank_threshold: float = 0.0,
    min_entity_jaccard: float = 0.15,
) -> Tuple[bool, Dict]:
    """
    L3 verification gate combining spaCy NER entity overlap and CPU cross-encoder.
    Rejects candidates when primary locations explicitly conflict or reranker rejects.
    """
    return verify_event_matches_batch(
        incoming_text,
        [candidate_text],
        rerank_threshold=rerank_threshold,
        min_entity_jaccard=min_entity_jaccard,
    )[0]
