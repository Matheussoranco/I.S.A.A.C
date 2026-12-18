
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import time
from copy import deepcopy
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from threading import RLock
from typing import Any

from isaac.core.state import SkillCandidate
from isaac.memory.embeddings import require_chromadb

logger = logging.getLogger(__name__)

MAX_REJECTION_LOG = 200
MANIFEST_VERSION = "0.3.0"
STABLE = "stable"
CANDIDATE = "candidate"


def _has_independent_evidence(meta: dict[str, Any]) -> bool:
    verification = meta.get("verification")
    checks = verification.get("checks", []) if isinstance(verification, dict) else []
    return meta.get("verification_evidence") == "behaviour" and any(
        isinstance(c, dict) and c.get("name") == "behavior_test" and c.get("status") == "passed"
        for c in checks
    )


_library_lock = RLock()
_committing: set[Path] = set()


def _locked(function: Any) -> Any:
    @wraps(function)
    def wrapped(self: SkillLibrary, *args: Any, **kwargs: Any) -> Any:
        with _library_lock:
            self._index = self._load_index()
            self._rejected = self._load_rejections()
            return function(self, *args, **kwargs)

    return wrapped


def _atomic_write(path: Path, text: str) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass
class PromotionOutcome:

    skill_name: str
    promoted: bool
    reason: str = ""
    evidence: str = "none"
    verification: dict[str, Any] | None = None

    def __bool__(self) -> bool:
        return self.promoted

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "promoted": self.promoted,
            "reason": self.reason,
            "evidence": self.evidence,
        }


def _get_chroma_client() -> Any | None:
    try:
        return require_chromadb()
    except ImportError as exc:
        logger.warning("Using keyword skill search: %s", exc)
        return None


class SkillLibrary:

    def __init__(self, skills_dir: Path) -> None:
        self._dir = skills_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._dir / "_index.json"
        with _library_lock:
            self._index: dict[str, dict[str, Any]] = self._load_index()
            self._rejected: list[dict[str, Any]] = self._load_rejections()
            if self._index_path.exists() and self._raw_manifest().get("version") != (
                MANIFEST_VERSION
            ):
                self._reclassify_legacy()
        self._collection: Any | None = None
        self._chroma_client: Any | None = None

    def _ensure_collection(self) -> Any | None:
        if self._collection is not None:
            return self._collection

        chromadb = _get_chroma_client()
        if chromadb is None:
            return None

        try:
            chroma_dir = self._dir / ".chromadb"
            chroma_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(chroma_dir),
            )
            self._chroma_client = client
            self._collection = client.get_or_create_collection(
                name="skills",
                metadata={"hnsw:space": "cosine"},
            )
            self._sync_index_to_collection()
            return self._collection
        except Exception:
            logger.warning(
                "ChromaDB initialisation failed — using keyword fallback.", exc_info=True
            )
            return None

    def _sync_index_to_collection(self) -> None:
        if self._collection is None:
            return
        existing = set(self._collection.get()["ids"])
        for name, meta in self._index.items():
            if name not in existing:
                doc = self._build_document(name, meta)
                self._collection.add(
                    ids=[name],
                    documents=[doc],
                    metadatas=[{"name": name, "task_context": meta.get("task_context", "")}],
                )

    @staticmethod
    def _build_document(name: str, meta: dict[str, Any]) -> str:
        parts = [
            f"skill: {name}",
            f"task: {meta.get('task_context', '')}",
        ]
        tags = meta.get("tags", [])
        if tags:
            parts.append(f"tags: {', '.join(tags)}")
        return " | ".join(parts)

    def _raw_manifest(self) -> dict[str, Any]:
        if not self._index_path.exists():
            return {}
        raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("skills", {}), dict):
            raise ValueError(f"Invalid skill manifest: {self._index_path}")
        return raw

    def _load_index(self) -> dict[str, dict[str, Any]]:
        return self._raw_manifest().get("skills", {})

    def _reclassify_legacy(self) -> None:
        changed = 0
        for meta in self._index.values():
            if "status" in meta:
                continue
            if _has_independent_evidence(meta):
                meta["status"] = STABLE
            else:
                meta["status"] = CANDIDATE
                meta["reclassified_from"] = str(meta.get("verification_evidence", "unverified"))
                meta["reclassified_reason"] = (
                    "T05: promotion needs a behavior test independent of the generated code; "
                    "the recorded evidence was self-reported or structural"
                )
                meta["verified"] = False
                changed += 1
        self._save_index()
        if changed:
            logger.warning(
                "Skill library %s: %d legacy skill(s) reclassified as candidates (T05).",
                self._dir,
                changed,
            )

    def _load_rejections(self) -> list[dict[str, Any]]:
        rejected = self._raw_manifest().get("rejected", [])
        return list(rejected) if isinstance(rejected, list) else []

    def _save_index(self) -> None:
        payload = {
            "version": MANIFEST_VERSION,
            "skills": self._index,
            "rejected": self._rejected[-MAX_REJECTION_LOG:],
        }
        _atomic_write(
            self._index_path,
            json.dumps(payload, indent=2, ensure_ascii=False),
        )

    @_locked
    def commit(
        self,
        candidate: SkillCandidate,
        *,
        verify: bool | None = None,
        verifier: Any | None = None,
    ) -> PromotionOutcome:
        path = self._dir.resolve()
        if path in _committing:
            return PromotionOutcome(candidate.name, False, "re-entrant skill commit blocked")
        _committing.add(path)
        try:
            return self._commit(deepcopy(candidate), verify=verify, verifier=verifier)
        finally:
            _committing.remove(path)

    def _commit(
        self,
        candidate: SkillCandidate,
        *,
        verify: bool | None = None,
        verifier: Any | None = None,
    ) -> PromotionOutcome:
        name = candidate.name.strip().replace(" ", "_").lower()
        if not name:
            logger.warning("Skill candidate has no name — skipping commit.")
            return PromotionOutcome("", False, "candidate has no name")
        if not re.fullmatch(r"[a-z0-9_][a-z0-9_-]*", name):
            return PromotionOutcome(name, False, "invalid skill name")

        outcome = self._verify(candidate, name, verify=verify, verifier=verifier)
        if not outcome.promoted:
            self._record_rejection(outcome, candidate)
            logger.info("Skill '%s' REJECTED by the promotion gate: %s", name, outcome.reason)
            return outcome

        py_path = self._dir / f"{name}.py"
        _atomic_write(py_path, candidate.code)

        status = STABLE if outcome.evidence == "behaviour" else CANDIDATE
        meta = {
            "name": name,
            "status": status,
            "input_schema": candidate.input_schema,
            "output_schema": candidate.output_schema,
            "task_context": candidate.task_context,
            "success_count": candidate.success_count,
            "skill_type": getattr(candidate, "skill_type", "code"),
            "tags": list(getattr(candidate, "tags", [])),
            "file": str(py_path.name),
            "verified": status == STABLE,
            "behavior_tests": list(getattr(candidate, "behavior_tests", []) or []),
            "verification_evidence": outcome.evidence,
            "verification_reason": outcome.reason,
            "verification": outcome.verification,
            "promoted_at": time.time(),
        }
        self._index[name] = meta
        self._save_index()

        collection = self._ensure_collection()
        if collection is not None:
            doc = self._build_document(name, meta)
            try:
                collection.upsert(
                    ids=[name],
                    documents=[doc],
                    metadatas=[{"name": name, "task_context": candidate.task_context}],
                )
            except Exception:
                logger.warning("ChromaDB upsert failed for skill '%s'.", name, exc_info=True)

        logger.info(
            "Skill '%s' PROMOTED to library at %s (evidence=%s)",
            name,
            py_path,
            outcome.evidence,
        )
        return outcome

    def _verify(
        self,
        candidate: SkillCandidate,
        name: str,
        *,
        verify: bool | None,
        verifier: Any | None,
    ) -> PromotionOutcome:
        from isaac.memory.skill_verification import verification_enabled

        enabled = verification_enabled() if verify is None else bool(verify)
        if not enabled:
            return PromotionOutcome(name, True, "verification disabled", evidence="unverified")

        try:
            if verifier is None:
                from isaac.memory.skill_verification import get_verifier

                verifier = get_verifier()
            result = verifier.verify(deepcopy(candidate))
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Skill verification crashed for '%s'", name)
            return PromotionOutcome(name, False, f"verifier crashed: {exc}")

        evidence = str(getattr(result, "evidence", "none"))
        behavioral = any(
            getattr(check, "name", "") == "behavior_test"
            and getattr(check, "status", "") == "passed"
            for check in getattr(result, "checks", [])
        )
        promoted = (
            bool(getattr(result, "verified", False)) and evidence == "behaviour" and behavioral
        )
        reason = str(getattr(result, "reason", ""))
        if getattr(result, "verified", False) and not promoted:
            reason = (
                "independent behavioral validation required: verifier reported no passed "
                "behavior_test"
            )
        return PromotionOutcome(
            skill_name=name,
            promoted=promoted,
            reason=reason,
            evidence=evidence,
            verification=result.to_dict() if hasattr(result, "to_dict") else None,
        )

    def _record_rejection(self, outcome: PromotionOutcome, candidate: SkillCandidate) -> None:
        self._rejected.append(
            {
                "name": outcome.skill_name,
                "reason": outcome.reason,
                "task_context": candidate.task_context[:300],
                "skill_type": getattr(candidate, "skill_type", "code"),
                "rejected_at": time.time(),
                "verification": outcome.verification,
            }
        )
        self._save_index()

    @_locked
    def promotion_stats(self) -> dict[str, Any]:
        reasons: dict[str, int] = {}
        for r in self._rejected:
            key = str(r.get("reason", "unknown")).split(";")[0].split(":")[0].strip() or "unknown"
            reasons[key] = reasons.get(key, 0) + 1
        evidence: dict[str, int] = {}
        status: dict[str, int] = {}
        for meta in self._index.values():
            key = str(meta.get("verification_evidence", "unverified"))
            evidence[key] = evidence.get(key, 0) + 1
            st = str(meta.get("status", CANDIDATE))
            status[st] = status.get(st, 0) + 1
        promoted = status.get(STABLE, 0)
        rejected = len(self._rejected)
        total = len(self._index) + rejected
        return {
            "promoted": promoted,
            "candidates": status.get(CANDIDATE, 0),
            "status_breakdown": status,
            "rejected": rejected,
            "considered": total,
            "promotion_rate": round(promoted / total, 4) if total else 0.0,
            "evidence_breakdown": evidence,
            "top_rejection_reasons": sorted(reasons.items(), key=lambda kv: -kv[1])[:5],
        }

    @property
    @_locked
    def rejections(self) -> list[dict[str, Any]]:
        return deepcopy(self._rejected)

    def _usable(self, name: str, include_candidates: bool) -> bool:
        meta = self._index.get(name)
        if meta is None:
            return False
        return include_candidates or meta.get("status") == STABLE

    @_locked
    def list_names(self, *, include_candidates: bool = False) -> list[str]:
        return [n for n in self._index if self._usable(n, include_candidates)]

    @_locked
    def get_code(self, name: str, *, include_candidates: bool = False) -> str | None:
        if not self._usable(name, include_candidates):
            return None
        entry = self._index[name]
        py_path = self._dir / entry["file"]
        if py_path.exists():
            return py_path.read_text(encoding="utf-8")
        return None

    @_locked
    def get_metadata(self, name: str) -> dict[str, Any] | None:
        return deepcopy(self._index.get(name))

    @_locked
    def search(self, query: str, top_k: int = 5, *, include_candidates: bool = False) -> list[str]:
        collection = self._ensure_collection()
        if collection is not None and collection.count() > 0:
            hits = self._search_chromadb(collection, query, collection.count())
        else:
            hits = self._search_keyword(query, len(self._index))
        return [n for n in hits if self._usable(n, include_candidates)][:top_k]

    def _search_chromadb(
        self,
        collection: Any,
        query: str,
        top_k: int,
    ) -> list[str]:
        try:
            results = collection.query(
                query_texts=[query],
                n_results=min(top_k, collection.count()),
            )
            ids = results.get("ids", [[]])[0]
            logger.debug("ChromaDB search for '%s' returned %d results.", query, len(ids))
            return ids
        except Exception:
            logger.warning("ChromaDB query failed — falling back to keyword.", exc_info=True)
            return self._search_keyword(query, top_k)

    def _search_keyword(self, query: str, top_k: int) -> list[str]:
        q = query.lower()
        scored: list[tuple[int, str]] = []
        for name, meta in self._index.items():
            score = 0
            if q in name:
                score += 2
            if q in meta.get("task_context", "").lower():
                score += 1
            if score:
                scored.append((score, name))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [name for _, name in scored[:top_k]]

    @property
    @_locked
    def size(self) -> int:
        return len(self._index)
