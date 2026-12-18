
from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Any

from isaac.core.state import WorldModel


def empty_world() -> WorldModel:
    return WorldModel()


def merge_observations(
    model: WorldModel,
    new_observations: list[str],
) -> WorldModel:
    combined = model.observations + new_observations
    return replace(
        model,
        files=dict(model.files),
        resources=dict(model.resources),
        constraints=list(model.constraints),
        observations=combined[-50:],
    )


def update_files(model: WorldModel, files: dict[str, str]) -> WorldModel:
    return replace(model, files={**model.files, **files})


def update_resources(model: WorldModel, resources: dict[str, Any]) -> WorldModel:
    return replace(model, resources={**model.resources, **resources})


def content_hash(data: str) -> str:
    return hashlib.sha256(data.encode()).hexdigest()[:16]
