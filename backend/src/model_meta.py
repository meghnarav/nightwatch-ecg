"""Read the settings saved beside a model checkpoint."""

import json
from pathlib import Path


def read_model_threshold(model_path: str | None, fallback: float | None = None) -> float | None:
    """Validation threshold from best_model_meta.json next to the checkpoint, if any."""
    if not model_path:
        return fallback
    try:
        meta = json.loads(Path(model_path).with_name("best_model_meta.json").read_text())
        op = meta.get("validation_operating_point")
        candidates = (meta.get("locked_threshold"), meta.get("threshold"), op.get("threshold") if isinstance(op, dict) else None)
        return next((float(v) for v in candidates if v is not None), fallback)
    except (OSError, ValueError, TypeError, AttributeError):
        return fallback
