"""Perceptual hash similarity ranking against locally indexed reference images."""
from __future__ import annotations

from typing import Any, Dict, List

from agents.source_finder_agent.hash_utils import distance_to_similarity, phash_hamming_distance
from agents.source_finder_agent.schemas import SourceMatchItem


def search_similar_images(
    query_phash: str,
    reference_items: List[Dict[str, Any]],
    top_k: int = 5,
    max_hamming: int = 12,
) -> List[SourceMatchItem]:
    matches: List[SourceMatchItem] = []
    for item in reference_items:
        ref_hash = item.get("phash")
        if not ref_hash:
            continue
        dist = phash_hamming_distance(query_phash, ref_hash)
        sim = distance_to_similarity(dist)
        if dist <= max_hamming:
            note = "Exact or near-identical perceptual hash" if dist <= 4 else (
                "High visual similarity (possible re-encode, crop, or tampered pair)" if dist <= 12 else "Moderate perceptual similarity"
            )
            matches.append(
                SourceMatchItem(
                    reference_id=str(item.get("reference_id", "")),
                    filename=str(item.get("filename", "")),
                    relative_path=str(item.get("relative_path", "")),
                    collection=str(item.get("collection", "local")),
                    is_tampered_variant=bool(item.get("is_tampered_variant", False)),
                    paired_original=item.get("paired_original"),
                    phash=ref_hash,
                    hamming_distance=dist,
                    similarity=sim,
                    indexed_at=item.get("indexed_at"),
                    note=note,
                )
            )

    matches.sort(key=lambda m: (m.hamming_distance, -m.similarity))
    return matches[:top_k]
