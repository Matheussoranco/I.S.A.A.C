from __future__ import annotations

import ast
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

logger = logging.getLogger(__name__)

#: Marker the harness prints so its verdict can be found in noisy stdout.
_RESULT_MARKER = "__ISAAC_SKILL_VERIFY__"

_HARNESS = """
import asyncio, doctest, inspect, json, os, sys, traceback

# ``python -I`` implies ``-P`` (3.11+), which keeps the script directory off
# sys.path — so the skill module would not be importable. Put it back
# explicitly; nothing else from the host environment is inherited.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_RESULT = {"checks": [], "ok": True}


def _invoke(target, kwargs):
    value = target(**kwargs)
    if inspect.isawaitable(value):
        async def wait():
            return await value
        return asyncio.run(wait())
    if inspect.isgenerator(value) or inspect.isasyncgen(value):
        raise TypeError("generator execution requires an explicit consuming _selftest")
    return value


def _add(name, status, detail=""):
    _RESULT["checks"].append({"name": name, "status": status, "detail": str(detail)[:400]})
    if status == "failed":
        _RESULT["ok"] = False


import skill_under_test as _mod

_add("import", "passed")

_public = [
    (n, o)
    for n, o in vars(_mod).items()
    if not n.startswith("_")
    and (inspect.isfunction(o) or inspect.isclass(o))
    and getattr(o, "__module__", "") == _mod.__name__
]
_RESULT["callables"] = sorted(n for n, _ in _public)

try:
    _res = doctest.testmod(_mod, verbose=False, report=False)
    if _res.attempted == 0:
        _add("doctest", "skipped", "no doctests in source")
    elif _res.failed:
        _add("doctest", "failed", "%d of %d doctests failed" % (_res.failed, _res.attempted))
    else:
        _add("doctest", "passed", "%d doctests" % _res.attempted)
except Exception as exc:
    _add("doctest", "failed", "doctest runner raised: %r" % (exc,))

_selftest = getattr(_mod, "_selftest", None)
if callable(_selftest):
    try:
        _out = _invoke(_selftest, {})
        if _out is False:
            _add("selftest", "failed", "_selftest() returned False")
        else:
            _add("selftest", "passed")
    except Exception:
        _add("selftest", "failed", traceback.format_exc(limit=3))
else:
    _add("selftest", "skipped", "no _selftest() defined")

_example_raw = os.environ.get("ISAAC_SKILL_EXAMPLE")
_example = (
    json.loads(_example_raw)
    if _example_raw
    else (json.loads(sys.argv[1]) if len(sys.argv) > 1 else None)
)
if isinstance(_example, dict):
    _target = None
    _preferred = _example.pop("__function__", None)
    if _preferred:
        _target = dict(_public).get(_preferred)
    elif _public:
        _target = _public[0][1]
    if _target is None:
        _add("example", "failed", "no callable to invoke with the example args")
    else:
        try:
            _invoke(_target, _example)
            _add("example", "passed", "called %s(**example)" % getattr(_target, "__name__", "?"))
        except TypeError as exc:
            _add("example", "failed", "signature mismatch: %s" % exc)
        except Exception:
            _add("example", "failed", traceback.format_exc(limit=3))
else:
    _add("example", "skipped", "no example args in input_schema")


# Behavior tests: expected values supplied from outside the skill's source.
def _norm(value):
    try:
        return json.loads(json.dumps(value))
    except (TypeError, ValueError):
        return repr(value)


def _matches_stdout(expected, printed, result):
    expected = str(expected).strip()
    if printed.strip() == expected:
        return True
    if result is None:
        return False
    if str(result).strip() == expected or repr(result).strip() == expected:
        return True
    try:
        import ast as _ast
        return _norm(_ast.literal_eval(expected)) == _norm(result)
    except Exception:
        return False


_tests_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "behavior_tests.json")
_tests = []
if os.path.exists(_tests_path):
    with open(_tests_path, encoding="utf-8") as _fh:
        _tests = json.load(_fh)
if not _tests:
    _add("behavior_test", "skipped", "no independent behavior tests supplied")
else:
    import contextlib, io, tempfile

    def _safe_name(name):
        parts = str(name).replace("\\\\", "/").split("/")
        return (
            bool(name)
            and not os.path.isabs(str(name))
            and ":" not in str(name)
            and all(p not in ("", ".", "..") for p in parts)
        )

    def _run_case(_i, _case):
        _fn_name = _case.get("function")
        _target = dict(_public).get(_fn_name) if _fn_name else (_public[0][1] if _public else None)
        if _target is None:
            return "case %d: no callable %r" % (_i, _fn_name)
        _names = list((_case.get("files") or {}).keys()) + list(
            (_case.get("expected_files") or {}).keys()
        ) + list(_case.get("absent_files") or [])
        if any(not _safe_name(n) for n in _names):
            return "case %d: fixture path outside the test directory" % _i
        _home = os.getcwd()
        _work = tempfile.mkdtemp(prefix="isaac-behavior-")
        try:
            for _name, _text in (_case.get("files") or {}).items():
                _path = os.path.join(_work, _name)
                os.makedirs(os.path.dirname(_path), exist_ok=True)
                with open(_path, "w", encoding="utf-8") as _fh:
                    _fh.write(str(_text))
            os.chdir(_work)
            _buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(_buf):
                    _got = _invoke(_target, dict(_case.get("args") or {}))
            except Exception as exc:
                return "case %d: raised %r" % (_i, exc)
            finally:
                os.chdir(_home)
            if "expected" in _case and _norm(_got) != _norm(_case["expected"]):
                return "case %d: expected %r, got %r" % (_i, _case["expected"], _got)
            if "expected_stdout" in _case and not _matches_stdout(
                _case["expected_stdout"], _buf.getvalue(), _got
            ):
                return "case %d: expected output %r, got %r (printed %r)" % (
                    _i, _case["expected_stdout"], _got, _buf.getvalue()[:100]
                )
            for _name, _text in (_case.get("expected_files") or {}).items():
                _path = os.path.join(_work, _name)
                if not os.path.isfile(_path):
                    return "case %d: expected file %r missing" % (_i, _name)
                with open(_path, encoding="utf-8") as _fh:
                    if _fh.read() != str(_text):
                        return "case %d: file %r has the wrong content" % (_i, _name)
            for _name in _case.get("absent_files") or []:
                if os.path.exists(os.path.join(_work, _name)):
                    return "case %d: file %r should not exist" % (_i, _name)
            return None
        finally:
            import shutil
            shutil.rmtree(_work, ignore_errors=True)

    _failures = [f for f in (_run_case(i, c) for i, c in enumerate(_tests)) if f]
    if _failures:
        _add("behavior_test", "failed", "; ".join(_failures))
    else:
        _add("behavior_test", "passed", "%d independent cases" % len(_tests))

print("{marker}" + json.dumps(_RESULT))
"""


@dataclass
class Check:
    """One verification step's verdict."""

    name: str
    status: str  # "passed" | "failed" | "skipped"
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


@dataclass
class VerificationOutcome:
    """Result of verifying one skill candidate."""

    skill_name: str
    verified: bool
    reason: str = ""
    checks: list[Check] = field(default_factory=list)
    callables: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    #: Strongest evidence obtained: "behaviour" (independent behavior tests
    #: passed), "self_test" (only the skill's own doctest/selftest/example
    #: passed), "import" (it merely loaded), or "static" (UI skills).
    evidence: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "verified": self.verified,
            "reason": self.reason,
            "evidence": self.evidence,
            "callables": list(self.callables),
            "duration_ms": round(self.duration_ms, 1),
            "checks": [c.to_dict() for c in self.checks],
        }


class SkillVerifier:
    """Re-execute a generated skill and decide whether it may be promoted."""

    #: Checks whose expected values come from outside the generated code.
    #: Only these can make a skill stable (T05, #78).
    INDEPENDENT = ("behavior_test",)
    #: Checks the generated code wrote for itself. They still reject a skill
    #: when they fail, but passing them proves only self-consistency.
    SELF_REPORTED = ("doctest", "selftest", "example")
    #: Kept for callers that predate T05; same as SELF_REPORTED + INDEPENDENT.
    BEHAVIOURAL = SELF_REPORTED + INDEPENDENT

    def __init__(
        self,
        *,
        timeout: int | None = None,
        require_sandbox: bool | None = None,
    ) -> None:
        self._timeout = timeout
        self._require_sandbox = require_sandbox

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def _settings(self) -> Any | None:
        try:
            from isaac.config.settings import get_settings

            return get_settings()
        except Exception:  # pragma: no cover - defensive
            return None

    @property
    def timeout(self) -> int:
        if self._timeout is not None:
            return int(self._timeout)
        s = self._settings()
        return int(getattr(s, "skill_verification_timeout", 20) or 20)

    @property
    def require_sandbox(self) -> bool:
        if self._require_sandbox is not None:
            return bool(self._require_sandbox)
        s = self._settings()
        # Missing/broken configuration must retain the isolation boundary.
        return bool(getattr(s, "skill_verification_require_sandbox", True))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def verify(self, candidate: Any) -> VerificationOutcome:
        """Verify *candidate* and return the outcome (never raises)."""
        start = time.monotonic()
        name = str(getattr(candidate, "name", "") or "").strip() or "<unnamed>"
        code = str(getattr(candidate, "code", "") or "")
        skill_type = str(getattr(candidate, "skill_type", "code") or "code")

        def done(
            verified: bool, reason: str, checks: list[Check], evidence: str = "none", **kw: Any
        ) -> VerificationOutcome:
            return VerificationOutcome(
                skill_name=name,
                verified=verified,
                reason=reason,
                checks=checks,
                duration_ms=(time.monotonic() - start) * 1000,
                evidence=evidence,
                **kw,
            )

        if not code.strip():
            return done(False, "empty skill body", [Check("syntax", "failed", "no code")])

        # 1. Static: does it parse, and does it define anything reusable? ---
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return done(False, f"syntax error: {exc}", [Check("syntax", "failed", str(exc))])
        checks = [Check("syntax", "passed")]

        defined = [
            n.name
            for n in tree.body
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            and not n.name.startswith("_")
        ]
        if not defined:
            checks.append(Check("callable", "failed", "no module-level def/class"))
            return done(False, "defines no reusable function or class", checks)
        checks.append(Check("callable", "passed", ", ".join(defined)))

        # 2. UI/Playwright skills cannot be replayed offline -----------------
        if skill_type == "ui":
            checks.append(Check("import", "skipped", "UI skill — replay needs a live browser"))
            return done(
                False,
                "UI skill needs behavioral replay; static checks cannot verify it",
                checks,
                evidence="static",
                callables=defined,
            )

        if self.require_sandbox and not _docker_available():
            checks.append(Check("import", "skipped", "Docker sandbox unavailable"))
            return done(
                False,
                "sandbox required but unavailable (ISAAC_SKILL_VERIFICATION_REQUIRE_SANDBOX=true)",
                checks,
            )

        # 3. Dynamic: run it -------------------------------------------------
        try:
            example = _example_args(candidate)
            tests = _behavior_tests(candidate)
            run = self._execute(code, example, tests)
        except Exception as exc:
            checks.append(Check("execution", "failed", str(exc)[:400]))
            return done(False, f"verification execution failed: {exc}", checks)
        checks.extend(run.checks)
        if not run.verified:
            return done(
                False,
                run.reason,
                checks,
                callables=run.callables or defined,
            )

        passed = {c.name for c in run.checks if c.status == "passed"}
        independent = [n for n in self.INDEPENDENT if n in passed]
        self_reported = [n for n in self.SELF_REPORTED if n in passed]
        if independent:
            evidence = "behaviour"
            reason = "executed; " + ", ".join(f"{n} passed" for n in independent)
        else:
            evidence = "self_test" if self_reported else "import"
            reason = (
                "independent behavioral validation required: no behavior test with an "
                "expected value from outside the generated code"
                + (f" ({', '.join(self_reported)} are self-reported)" if self_reported else "")
            )
        return done(
            bool(independent), reason, checks, evidence=evidence, callables=run.callables or defined
        )

    # ------------------------------------------------------------------
    # Subprocess execution
    # ------------------------------------------------------------------

    def _execute(
        self, code: str, example: dict | None, tests: list[dict[str, Any]] | None = None
    ) -> VerificationOutcome:
        """Run the harness against *code* in Docker (or an explicit dev fallback)."""
        harness = _HARNESS.replace("{marker}", _RESULT_MARKER)
        from isaac.sandbox.mounts import make_container_readable, staged_input

        with staged_input(prefix="isaac-skillverify-") as root:
            (root / "skill_under_test.py").write_text(code, encoding="utf-8")
            if tests:
                (root / "behavior_tests.json").write_text(json.dumps(tests), encoding="utf-8")
            # The hardened image's entrypoint executes /input/task.py. Keeping
            # that contract avoids bypassing its startup boundary.
            harness_path = root / "task.py"
            harness_path.write_text(harness, encoding="utf-8")
            make_container_readable(root)
            try:
                if self.require_sandbox:
                    stdout, stderr, returncode = self._execute_in_docker(root, example)
                else:
                    argv = [sys.executable, "-I", str(harness_path)]
                    if example is not None:
                        argv.append(json.dumps(example))
                    proc = subprocess.run(
                        argv,
                        cwd=str(root),
                        capture_output=True,
                        text=True,
                        timeout=self.timeout,
                        check=False,
                    )
                    stdout, stderr, returncode = proc.stdout, proc.stderr, proc.returncode
            except subprocess.TimeoutExpired:
                return VerificationOutcome(
                    skill_name="",
                    verified=False,
                    reason=f"verification run exceeded {self.timeout}s",
                    checks=[Check("import", "failed", f"timeout after {self.timeout}s")],
                )
            except Exception as exc:  # Docker and process startup both fail closed
                return VerificationOutcome(
                    skill_name="",
                    verified=False,
                    reason=f"could not start isolated verification: {exc}",
                    checks=[Check("import", "failed", str(exc)[:400])],
                )

        payload = _parse_marker(stdout)
        if payload is None or returncode != 0:
            detail = (stderr or stdout or "").strip()[-400:]
            return VerificationOutcome(
                skill_name="",
                verified=False,
                reason="skill failed to import/execute",
                checks=[Check("import", "failed", detail or f"exit code {returncode}")],
            )

        raw_checks = payload.get("checks")
        expected = {"import", "doctest", "selftest", "example", "behavior_test"}
        if (
            not isinstance(raw_checks, list)
            or len(raw_checks) != len(expected)
            or any(
                not isinstance(c, dict)
                or c.get("name") not in expected
                or c.get("status") not in {"passed", "failed", "skipped"}
                for c in raw_checks
            )
            or {c["name"] for c in raw_checks} != expected
            or not isinstance(payload.get("callables"), list)
        ):
            return VerificationOutcome("", False, reason="invalid verification harness verdict")
        checks = [
            Check(str(c.get("name", "?")), str(c.get("status", "failed")), str(c.get("detail", "")))
            for c in raw_checks
        ]
        if payload.get("ok") is not True:
            checks.append(Check("execution", "failed", "harness did not confirm success"))
        if not any(c.name == "import" and c.passed for c in checks):
            checks.append(Check("execution", "failed", "import was not executed"))
        if not payload["callables"]:
            checks.append(Check("callable", "failed", "no public callable after import"))
        failed = [c for c in checks if c.status == "failed"]
        return VerificationOutcome(
            skill_name="",
            verified=not failed,
            reason="; ".join(f"{c.name}: {c.detail}" for c in failed)[:400],
            checks=checks,
            callables=[str(x) for x in payload.get("callables", [])],
        )

    def _execute_in_docker(
        self,
        root: Path,
        example: dict | None,
    ) -> tuple[str, str, int]:
        """Execute the prepared verification harness in the hardened container."""
        from isaac.config.settings import get_settings
        from isaac.sandbox.manager import SandboxManager
        from isaac.sandbox.mounts import input_mount_mode
        from isaac.sandbox.security import default_policy

        manager = SandboxManager(get_settings().sandbox.image, default_policy())
        container = None
        command = ["python", "-I", "/input/task.py"]
        environment = {"ISAAC_SKILL_EXAMPLE": json.dumps(example)} if example is not None else None
        try:
            container = manager.create_container(
                command=command,
                volumes={str(root): {"bind": "/input", "mode": input_mount_mode("ro")}},
                environment=environment,
            )
            manager.start(container)
            returncode = manager.wait(container, timeout=self.timeout)
            stdout, stderr = manager.logs(container)
            return stdout, stderr, returncode
        finally:
            if container is not None:
                manager.destroy(container)
            manager.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_marker(stdout: str) -> dict | None:
    """Extract the harness verdict from *stdout*."""
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(_RESULT_MARKER):
            try:
                payload = json.loads(line[len(_RESULT_MARKER) :])
                return payload if isinstance(payload, dict) else None
            except ValueError:  # pragma: no cover - defensive
                return None
    return None


def _example_args(candidate: Any) -> dict | None:
    """Pull example call arguments out of a candidate's ``input_schema``.

    Recognised shapes::

        {"example": {"grid": [[1]]}}
        {"example": {"grid": [[1]]}, "__function__": "rotate"}

    Returns ``None`` when no JSON-serialisable example is available.
    """
    schema = getattr(candidate, "input_schema", None)
    if not isinstance(schema, dict):
        return None
    example = schema.get("example")
    if not isinstance(example, dict):
        return None
    payload = dict(example)
    fn = schema.get("function") or schema.get("__function__")
    if fn:
        payload["__function__"] = str(fn)
    try:
        json.dumps(payload)
    except (TypeError, ValueError):
        return None
    return payload


def _behavior_tests(candidate: Any) -> list[dict[str, Any]]:
    """Return the candidate's well-formed, JSON-serialisable behavior tests.

    A case needs ``args`` (a dict) and at least one expectation: ``expected``
    (return value), ``expected_stdout``, or ``expected_files`` / ``absent_files``
    (final state of a scratch directory seeded from ``files``). Malformed cases
    are dropped here, so they can never count as evidence.
    """
    expectations = ("expected", "expected_stdout", "expected_files", "absent_files")
    raw = getattr(candidate, "behavior_tests", None) or []
    cases: list[dict[str, Any]] = []
    for case in raw if isinstance(raw, list) else []:
        if not isinstance(case, dict) or not isinstance(case.get("args", {}), dict):
            continue
        if not any(key in case for key in expectations):
            continue
        try:
            json.dumps(case)
        except (TypeError, ValueError):
            continue
        cases.append(dict(case))
    return cases


def _docker_available() -> bool:
    """Best-effort check for a usable Docker daemon."""
    try:
        import docker  # type: ignore[import-not-found]

        client = docker.from_env()
        try:
            client.ping()
            return True
        finally:
            client.close()
    except Exception:
        return False


_verifier: SkillVerifier | None = None
_verifier_lock = Lock()


def get_verifier() -> SkillVerifier:
    """Return the process-wide :class:`SkillVerifier`."""
    global _verifier
    with _verifier_lock:
        if _verifier is None:
            _verifier = SkillVerifier()
        return _verifier


def verification_enabled() -> bool:
    """Whether the promotion gate is switched on (``ISAAC_SKILL_VERIFICATION_ENABLED``)."""
    try:
        from isaac.config.settings import get_settings

        return bool(get_settings().skill_verification_enabled)
    except Exception:  # pragma: no cover - defensive
        return True
