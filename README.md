# HistoPrompt-LoRA

This repository contains the reproducible implementation for self-supervised,
domain-generalizable histopathology representation learning on Camelyon17-WILDS.

## Phase 1 foundation

The project uses a Python `venv` (Conda is not available on the target CVLab
host). The foundation is intentionally dependency-light; PyTorch and model/data
dependencies are added in later approved phases.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python -m ruff check .
python -m ruff format --check .
```

Do not place datasets, checkpoints, credentials, or host-specific paths in the
repository. Supply those through a local config file or command-line arguments.
