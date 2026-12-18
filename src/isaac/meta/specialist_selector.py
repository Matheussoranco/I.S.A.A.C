
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

SPECIALIST_TASK_TYPE = "specialist"

DEFAULT_PRIOR_MEAN = 0.7
DEFAULT_PRIOR_STRENGTH = 3.0

DEFAULT_MIN_RUNS = 2


@dataclass(frozen=True)
class SpecialistScore:

    name: str
    wins: int = 0
    losses: int = 0
    prior_mean: float = DEFAULT_PRIOR_MEAN
    prior_strength: float = DEFAULT_PRIOR_STRENGTH

    @property
    def runs(self) -> int:
        return self.wins + self.losses

    @property
    def raw_win_rate(self) -> float:
        return self.wins / self.runs if self.runs else 0.0

    @property
    def score(self) -> float:
        return (self.wins + self.prior_mean * self.prior_strength) / (
            self.runs + self.prior_strength
        )

    @property
    def is_cold(self) -> bool:
        return self.runs < DEFAULT_MIN_RUNS

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "wins": self.wins,
            "losses": self.losses,
            "runs": self.runs,
            "raw_win_rate": round(self.raw_win_rate, 4),
            "score": round(self.score, 4),
            "cold": self.is_cold,
        }


class SpecialistSelector:

    def __init__(
        self,
        learner: Any | None = None,
        *,
        prior_mean: float = DEFAULT_PRIOR_MEAN,
        prior_strength: float = DEFAULT_PRIOR_STRENGTH,
        task_type: str = SPECIALIST_TASK_TYPE,
    ) -> None:
        self._learner = learner
        self.prior_mean = max(0.0, min(1.0, prior_mean))
        self.prior_strength = max(0.0, prior_strength)
        self.task_type = task_type

    def _get_learner(self) -> Any | None:
        if self._learner is not None:
            return self._learner
        try:
            from isaac.meta.learner import get_learner

            self._learner = get_learner()
        except Exception:  # pragma: no cover - learning is always best-effort
            logger.debug("MetaLearner unavailable; selector falls back to priors", exc_info=True)
            return None
        return self._learner

    def _history(self) -> dict[str, tuple[int, int]]:
        learner = self._get_learner()
        if learner is None:
            return {}
        try:
            rows = learner.get_best_strategy(self.task_type)
        except Exception:  # pragma: no cover - defensive
            logger.debug("MetaLearner query failed", exc_info=True)
            return {}
        out: dict[str, tuple[int, int]] = {}
        for row in rows:
            name = str(row.get("strategy", "")).strip().lower()
            if not name:
                continue
            out[name] = (int(row.get("wins", 0) or 0), int(row.get("losses", 0) or 0))
        return out

    def scores(self, names: Sequence[str]) -> dict[str, SpecialistScore]:
        history = self._history()
        out: dict[str, SpecialistScore] = {}
        for raw in names:
            key = str(raw).strip().lower()
            wins, losses = history.get(key, (0, 0))
            out[str(raw)] = SpecialistScore(
                name=str(raw),
                wins=wins,
                losses=losses,
                prior_mean=self.prior_mean,
                prior_strength=self.prior_strength,
            )
        return out

    def rank(self, names: Sequence[str]) -> list[str]:
        scored = self.scores(names)
        return sorted(names, key=lambda n: -scored[str(n)].score)

    def best(self, names: Sequence[str], default: str = "generalist") -> str:
        ranked = self.rank(names)
        return str(ranked[0]) if ranked else default

    def annotate_roster(self, roster: Sequence[dict]) -> list[dict]:
        cards = [dict(c) for c in roster]
        names = [str(c.get("name", "")) for c in cards]
        scored = self.scores(names)
        for card in cards:
            s = scored[str(card.get("name", ""))]
            card["score"] = round(s.score, 3)
            card["track_record"] = (
                "no track record yet"
                if s.runs == 0
                else f"{s.wins}/{s.runs} succeeded ({s.raw_win_rate:.0%})"
            )
        cards.sort(key=lambda c: -float(c.get("score", 0.0)))
        return cards

    def record(
        self,
        specialist: str,
        *,
        success: bool,
        task_desc: str = "",
        duration_ms: float = 0.0,
        session_id: str = "",
    ) -> None:
        learner = self._get_learner()
        if learner is None:
            return
        try:
            learner.record(
                task_desc=task_desc or specialist,
                task_type=self.task_type,
                strategy=str(specialist).strip().lower(),
                success=success,
                duration_ms=duration_ms,
                session_id=session_id,
            )
        except Exception:  # pragma: no cover - learning is best-effort
            logger.debug("Failed to record specialist outcome", exc_info=True)

    def summary(self, names: Sequence[str] | None = None) -> list[dict[str, Any]]:
        if names is None:
            names = sorted(self._history())
        return [s.to_dict() for s in self.rank_scores(names)]

    def rank_scores(self, names: Sequence[str]) -> list[SpecialistScore]:
        scored = self.scores(names)
        return sorted((scored[str(n)] for n in names), key=lambda s: -s.score)


_selector: SpecialistSelector | None = None


def get_selector() -> SpecialistSelector:
    global _selector
    if _selector is None:
        _selector = SpecialistSelector()
    return _selector


def reset_selector() -> None:
    global _selector
    _selector = None


def selection_enabled() -> bool:
    try:
        from isaac.config.settings import get_settings

        return bool(get_settings().meta_specialist_selection)
    except Exception:  # pragma: no cover - defensive
        return False
