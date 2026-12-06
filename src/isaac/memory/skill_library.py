"""Long-term Skill Library — persistent store of *verified* reusable Programs.

Each skill is a parameterised Python function that was successfully
generalised from a concrete task solution.  Skills are stored as:

* ``skills/{name}.py``  — executable Python source.
* ``skills/_index.json`` — manifest with metadata, verification evidence, and
  the rejection log.

Retrieval is performed via cosine similarity on embeddings (ChromaDB)
with a keyword fallback when ChromaDB is unavailable.

Promotion gate (1.5.0)
----------------------
:meth:`SkillLibrary.commit` no longer promotes on faith.  Unless verification
is switched off (``ISAAC_SKILL_VERIFICATION_ENABLED=false``) or the caller
passes ``verify=False``, every candidate is re-executed by
:class:`~isaac.memory.skill_verification.SkillVerifier` first; a candidate that
does not parse, does not define a callable, or blows up on import is
**rejected** — its source is never written to the library — and the rejection
is recorded under ``rejected`` in the manifest so promote/reject counts are
reportable via :meth:`SkillLibrary.promotion_stats`.

Stable vs candidate (T05, #78)
------------------------------
Every stored skill has a ``status``. Only ``stable`` skills are returned by
:meth:`~SkillLibrary.list_names`, :meth:`~SkillLibrary.search` and
:meth:`~SkillLibrary.get_code`, so cron, specialists, MCP and memory recall
never reuse anything else. A skill is stable only when it passed behavior tests
whose expected values came from outside its own source (see
:mod:`isaac.memory.skill_verification`). Skills committed with the gate off, UI
macros, and every skill from a manifest older than 0.3.0 are ``candidate``.
"""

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

#: How many rejection records to keep in the manifest.
MAX_REJECTION_LOG = 200
#: Manifest version that introduced ``status`` (T05).
MANIFEST_VERSION = "0.3.0"
STABLE = "stable"
CANDIDATE = "candidate"


def _has_independent_evidence(meta: dict[str, Any]) -> bool:
    """True when the stored verification shows a passed independent behavior test."""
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
    """Whether a candidate made it into the library, and why (not)."""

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
    """Lazy-load a persistent ChromaDB client, returning None on failure."""
    try:
        return require_chromadb()
    except ImportError as exc:
        logger.warning("Using keyword skill search: %s", exc)
        return None


class SkillLibrary:
    """CRUD + semantic-search interface over the skill directory.

    Parameters
    ----------
    skills_dir:
        Root path where ``.py`` skill files and ``_index.json`` live.
    """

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

    # -- ChromaDB lazy init -------------------------------------------------

    def _ensure_collection(self) -> Any | None:
        """Return the ChromaDB collection, creating it on first access."""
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
            # Sync any index entries that aren't yet in the collection
            self._sync_index_to_collection()
            return self._collection
        except Exception:
            logger.warning(
                "ChromaDB initialisation failed — using keyword fallback.", exc_info=True
            )
            return None

    def _sync_index_to_collection(self) -> None:
        """Ensure every indexed skill has a ChromaDB document."""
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
        """Build a searchable document string from skill metadata."""
        parts = [
            f"skill: {name}",
            f"task: {meta.get('task_context', '')}",
        ]
        tags = meta.get("tags", [])
        if tags:
            parts.append(f"tags: {', '.join(tags)}")
        return " | ".join(parts)

    # -- persistence --------------------------------------------------------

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
        """Give every pre-0.3.0 skill a status; nothing old is stable by default.

        Before T05 a doctest or ``_selftest`` written by the generator counted
        as behavioral evidence, and import-only skills were promoted too. None
        of that is independent of the generated code, so such skills become
        candidates: kept on disk, but not retrieved for reuse.
        """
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

    # -- write --------------------------------------------------------------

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
        """Promote a *SkillCandidate* into the persistent library, if it works.

        The candidate is re-executed first (see
        :mod:`isaac.memory.skill_verification`).  Only on success is the Python
        source written to ``skills/{name}.py``, the manifest updated, and the
        skill upserted into ChromaDB.  A rejected candidate leaves no ``.py``
        behind — just a row in the manifest's ``rejected`` log.

        Args:
            candidate: The skill to promote.
            verify: Force the gate on/off. ``None`` (default) reads
                ``ISAAC_SKILL_VERIFICATION_ENABLED``.
            verifier: Optional :class:`~isaac.memory.skill_verification.SkillVerifier`
                override (tests inject a stub).

        Returns:
            A :class:`PromotionOutcome`; truthy when the skill was promoted.
        """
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

        # Upsert into ChromaDB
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

    # -- verification gate --------------------------------------------------

    def _verify(
        self,
        candidate: SkillCandidate,
        name: str,
        *,
        verify: bool | None,
        verifier: Any | None,
    ) -> PromotionOutcome:
        """Run the promotion gate and translate it into a :class:`PromotionOutcome`."""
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
        """Append a rejected candidate to the manifest's rejection log."""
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
        """Return promote/reject counts and the top rejection reasons.

        This is what makes the gate *reportable* rather than merely present.
        """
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
        # "promoted" means promoted to stable; candidates are stored, not promoted.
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
        """The recorded rejection log (newest last)."""
        return deepcopy(self._rejected)

    # -- read ---------------------------------------------------------------

    def _usable(self, name: str, include_candidates: bool) -> bool:
        meta = self._index.get(name)
        if meta is None:
            return False
        return include_candidates or meta.get("status") == STABLE

    @_locked
    def list_names(self, *, include_candidates: bool = False) -> list[str]:
        """Return stable skill names (or every stored name with *include_candidates*)."""
        return [n for n in self._index if self._usable(n, include_candidates)]

    @_locked
    def get_code(self, name: str, *, include_candidates: bool = False) -> str | None:
        """Return the Python source of a stable skill, or ``None``.

        Candidates are only returned with *include_candidates*, for inspection;
        nothing that executes skills should pass it.
        """
        if not self._usable(name, include_candidates):
            return None
        entry = self._index[name]
        py_path = self._dir / entry["file"]
        if py_path.exists():
            return py_path.read_text(encoding="utf-8")
        return None

    @_locked
    def get_metadata(self, name: str) -> dict[str, Any] | None:
        """Return the index entry for a skill."""
        return deepcopy(self._index.get(name))

    @_locked
    def search(self, query: str, top_k: int = 5, *, include_candidates: bool = False) -> list[str]:
        """Search for stable skills relevant to *query*.

        Uses ChromaDB embedding similarity when available, falling back to
        keyword matching otherwise. Candidates are left out unless
        *include_candidates* is set.
        """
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
        """Semantic search via ChromaDB embedding similarity."""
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
        """Naïve keyword search over skill names and task contexts."""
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
