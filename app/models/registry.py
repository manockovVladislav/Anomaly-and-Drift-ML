import json
import os
from datetime import datetime
from typing import Any, Dict, Optional

from joblib import dump, load
from app.core.config import settings

REGISTRY_FILE = os.path.join(settings.model_dir, "registry.json")

def ensure_dirs() -> None:
    os.makedirs(settings.model_dir, exist_ok=True)

def _load_registry() -> Dict[str, Any]:
    ensure_dirs()
    if not os.path.exists(REGISTRY_FILE):
        return {}
    with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}

def _save_registry(reg: Dict[str, Any]) -> None:
    ensure_dirs()
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=2)

def save_model(model_id: str, pipeline: Any, *, n_train: int, contamination: float) -> Dict[str, Any]:
    ensure_dirs()
    model_path = os.path.join(settings.model_dir, f"{model_id}.joblib")
    dump(pipeline, model_path)

    reg = _load_registry()
    info = {
        "model_id": model_id,
        "n_train": n_train,
        "contamination": contamination,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "path": model_path,
    }
    reg[model_id] = info
    _save_registry(reg)
    return info

def load_model(model_id: str) -> Optional[Any]:
    model_path = os.path.join(settings.model_dir, f"{model_id}.joblib")
    if not os.path.exists(model_path):
        return None
    return load(model_path)

def get_model_info(model_id: str) -> Optional[Dict[str, Any]]:
    reg = _load_registry()
    return reg.get(model_id)

def list_models() -> Dict[str, Any]:
    return _load_registry()
