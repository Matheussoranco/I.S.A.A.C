"""VisionExpert — grid / image perception.

Reports connected-component object counts, basic symmetries, and dominant
colour distributions over 2D integer grids without depending on the archived
ARC solver package.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from isaac.specialists.experts.base import Expert, ExpertNotApplicable, ExpertResponse

logger = logging.getLogger(__name__)


def _extract_grid_objects(grid: Any) -> list[dict[str, int]]:
    rows, cols = grid.shape
    visited = [[False] * cols for _ in range(rows)]
    objects: list[dict[str, int]] = []
    for r in range(rows):
        for c in range(cols):
            colour = int(grid[r, c])
            if colour == 0 or visited[r][c]:
                continue
            stack = [(r, c)]
            visited[r][c] = True
            size = 0
            while stack:
                cr, cc = stack.pop()
                size += 1
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if (
                        0 <= nr < rows
                        and 0 <= nc < cols
                        and not visited[nr][nc]
                        and int(grid[nr, nc]) == colour
                    ):
                        visited[nr][nc] = True
                        stack.append((nr, nc))
            objects.append({"colour": colour, "size": size})
    return objects


def _detect_grid_symmetry(grid: Any, np: Any) -> dict[str, bool]:
    return {
        "horizontal": bool(np.array_equal(grid, np.fliplr(grid))),
        "vertical": bool(np.array_equal(grid, np.flipud(grid))),
        "rot180": bool(np.array_equal(grid, np.rot90(grid, 2))),
    }


class VisionExpert(Expert):
    name: ClassVar[str] = "vision"
    domains: ClassVar[tuple[str, ...]] = ("vision", "perception", "grid")
    description: ClassVar[str] = "Grid/image perception — objects, symmetry, colours."
    cost: ClassVar[float] = 0.2

    def can_handle(self, query: str, context: dict[str, Any] | None = None) -> float:
        ctx = context or {}
        if ctx.get("grid") is not None or ctx.get("image_path"):
            return 0.85
        q = query.lower()
        if any(
            s in q
            for s in (
                "describe the grid",
                "how many objects",
                "is it symmetric",
                "count colours",
                "count colors",
            )
        ):
            return 0.7
        return 0.0

    def _answer(self, query: str, context: dict[str, Any]) -> ExpertResponse:
        grid = context.get("grid")
        if grid is None:
            raise ExpertNotApplicable("no grid in context")

        try:
            import numpy as np
        except ImportError as exc:
            raise ExpertNotApplicable(str(exc)) from exc

        arr = np.asarray(grid)
        if arr.ndim != 2:
            raise ExpertNotApplicable("expected a 2D grid")

        objects = _extract_grid_objects(arr)
        symmetry = _detect_grid_symmetry(arr, np)
        unique, counts = np.unique(arr, return_counts=True)
        colour_dist = sorted(
            zip(unique.tolist(), counts.tolist(), strict=False),
            key=lambda x: -x[1],
        )

        text = (
            f"Grid {arr.shape}: {len(objects)} objects, "
            f"symmetry={symmetry}, colours={colour_dist[:5]}"
        )

        return ExpertResponse(
            expert=self.name,
            answer=text,
            confidence=0.9,
            evidence=[
                f"object_count={len(objects)}",
                f"symmetry={symmetry}",
            ],
            artifacts={
                "objects": objects[:20],
                "symmetry": symmetry,
                "colour_distribution": colour_dist,
            },
        )
