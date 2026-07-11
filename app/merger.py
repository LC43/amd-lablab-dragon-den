from __future__ import annotations

from typing import Any

from app.graph import ObservationGraph
from app.logger import logger


def merge_observations(
    vision_results: list[dict[str, Any]],
    transcript: str,
) -> dict[str, Any]:
    merged = ObservationGraph()

    for result in vision_results:
        graph = ObservationGraph.from_vision_result(result)
        merged.merge(graph)

    merged.transcript = transcript

    canonical = merged.to_canonical_json()
    logger.info(
        "Merged %d vision results + transcript into canonical JSON",
        len(vision_results),
    )
    return canonical
