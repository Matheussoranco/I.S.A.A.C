## Description
<!-- What does this PR do? Reference the related issue with "Fixes #N" or "Closes #N". -->

Fixes #

## Type of Change
- [ ] Bug fix (non-breaking change that fixes an issue)
- [ ] New feature (non-breaking change that adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to change)
- [ ] Documentation update
- [ ] Refactor / internal improvement

## How Has This Been Tested?
<!-- Describe the tests that were run and how to reproduce them. -->

## Checklist
- [ ] Branch based on `main`
- [ ] `ruff check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py` passes
- [ ] `ruff format --check src/ tests/ scripts/doctor_smoke.py scripts/validate_release_tag.py` passes
- [ ] `mypy src/isaac scripts/doctor_smoke.py scripts/validate_release_tag.py --ignore-missing-imports` passes
- [ ] `pytest tests/` passes
- [ ] New/changed public functions have docstrings
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] No secrets, API keys, or `.env` files included
