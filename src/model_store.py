import json
from pathlib import Path

import joblib

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def save_model(model, info: dict, version: str, root: Path = MODEL_DIR) -> Path:
    """Store a model and its details. An existing version is never overwritten."""
    folder = root / version
    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, folder / "model.joblib")
    (folder / "info.json").write_text(json.dumps({"version": version, **info}, indent=2))
    return folder


def load_model(version: str, root: Path = MODEL_DIR):
    folder = root / version
    info = json.loads((folder / "info.json").read_text())
    return joblib.load(folder / "model.joblib"), info