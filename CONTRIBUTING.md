# Contributing to I.S.A.A.C.

Thank you for your interest in contributing! Below is everything you need to get started.

---

## Branch Model

| Branch | Purpose |
|--------|---------|
| `main` | Single integration and release branch. Open PRs against `main`; never push directly. |
| `feat/<topic>` | Feature branches, cut from `main` (e.g. `feat/T01-documentation-sync`). |
| `fix/<topic>` | Bug-fix branches, cut from `main`. |

---

## Development Setup

```bash
git clone https://github.com/Matheussoranco/I.S.A.A.C.git
cd I.S.A.A.C
git checkout main

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -e ".[dev,browser,calendar]"
```

---

## Running Tests

```bash
pytest tests/ --tb=short
```

After installing the package, run `python scripts/doctor_smoke.py` to reproduce
the CI check of the installed `isaac doctor` command. It uses an isolated
temporary profile and a loopback Ollama fixture to check exit codes `0` and `1`
with the model present and missing, respectively. It does not require a real
Ollama daemon, a model download, Docker, or API credentials.

Docker must be running for sandbox/execution tests (they will auto-skip if Docker is unavailable).

---

## Code Style

This project uses **Ruff** for linting and formatting, and **mypy** for type-checking.

```bash
# Lint (same scope as CI)
ruff check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py

# Format
ruff format --check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py

# Type check
mypy src/isaac scripts/doctor_smoke.py scripts/validate_release_tag.py --ignore-missing-imports
```

CI runs all three on every PR. Please ensure they pass locally before pushing.

Style notes:
- Line length: 100 characters
- Python 3.12+ syntax (use `X | Y` union types, `match` where appropriate)
- All public functions must have docstrings
- All tool `execute()` methods must be `async def`

---

## Pull Request Checklist

Before opening a PR, confirm:

- [ ] Branch is based on `main`
- [ ] `ruff check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py` passes with no errors
- [ ] `ruff format --check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py` passes
- [ ] `mypy src/isaac scripts/doctor_smoke.py scripts/validate_release_tag.py --ignore-missing-imports` passes (or you've documented why a suppression is needed)
- [ ] `pytest tests/` passes
- [ ] New features include at least one test
- [ ] Bug fixes include a regression test
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] Docstrings added/updated for all changed public functions

---

## Reporting Issues

Use the GitHub issue templates:
- **Bug report** — for reproducible defects
- **Feature request** — for enhancements

For security vulnerabilities, see [SECURITY.md](SECURITY.md) — **do not open a public issue**.

---

## Areas Actively Seeking Contributions

- ISAAC 2.0 roadmap tickets (see GitHub issues `#71` and `#72`)
- Open protocol connectors (IMAP/SMTP, CalDAV, CardDAV) and local test servers
- End-to-end integration tests for the full graph pipeline
- Prompt-injection evaluation datasets and egress auditing
