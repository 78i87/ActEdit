# AGENTS.md

## Purpose
This repository hosts **ActEdit**, a Gradio app for targeted behavior editing of Hugging Face causal LLMs using probing, SVD, projection, verification, and safetensors export.

## Environment Assumptions
- Primary runtime is a **rental GPU environment** (Linux + CUDA), not local development.
- Do not assume dependencies are installed locally.
- Do not install/uninstall packages unless the user explicitly asks.
- Use pinned versions in `requirements.txt` for reproducibility.

## Key Paths
- UI entrypoint: `app.py`
- Model/device logic: `actedit/model_manager.py`
- Activation probing: `actedit/probe.py`
- SVD analysis: `actedit/analysis.py`
- Weight editing: `actedit/editor.py`
- Verification: `actedit/verify.py`
- Export: `actedit/export.py`
- Prompt presets: `actedit/presets.py`
- Tests: `tests/`

## Working Rules
- Keep changes surgical; avoid broad refactors unless requested.
- Preserve current behavior unless fixing a bug or implementing a requested change.
- Prefer explicit errors over silent fallback for model/export integrity.
- Keep state session-scoped in the UI path; avoid global mutable runtime state.
- For model inputs, resolve device from model internals (do not use `model.device`).

## Validation Strategy
When dependencies are available, run:
```bash
python -m pytest -q
```

When they are not available, use lightweight checks only:
```bash
python -m py_compile app.py actedit/*.py tests/*.py
```

## Deployment / Runtime
Typical rental GPU bootstrap:
```bash
pip install -r requirements.txt
python app.py
```

## CI
- GitHub Actions workflow is in `.github/workflows/tests.yml`.
- Keep tests CPU-friendly and fast; avoid requiring large model downloads.

## Notes for Future Agents
- If you add heavy dependencies or change versions, update `requirements.txt` and explain why.
- If you change interfaces between modules, update callers in the same change.
- Add or update tests for every bug fix in core logic (`probe`, `analysis`, `verify`, `export`, `model_manager`).
