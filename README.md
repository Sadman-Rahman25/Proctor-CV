# Proctor-CV

Computer vision exam proctoring system with a bias-fairness audit as the headline deliverable.

**Status:** Day 1 scaffolded. See `PROJECT_PLAN.md`.

## Setup

Python 3.11 required. MediaPipe and its dependencies are strictly pinned in requirements.txt because pip resolver bumps break the install. Always install with:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env
```

## Verify

```powershell
python -m scripts.verify_env
```

Expected: `ALL CHECKS PASSED.`
