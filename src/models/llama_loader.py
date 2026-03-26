import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.device import resolve_torch_dtype


LOGGER = logging.getLogger(__name__)
ACTIVE_MODEL_FILE = "active_model_path.txt"


def _sanitize_repo_id(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def _is_model_dir_ready(model_dir: Path) -> bool:
    if not model_dir.exists() or not model_dir.is_dir():
        return False
    return (model_dir / "config.json").exists()


def _write_active_model(model_cache_dir: Path, active_model_path: Path) -> None:
    marker_path = model_cache_dir / ACTIVE_MODEL_FILE
    marker_path.write_text(str(active_model_path), encoding="utf-8")


def _read_active_model(model_cache_dir: Path) -> Optional[Path]:
    marker_path = model_cache_dir / ACTIVE_MODEL_FILE
    if not marker_path.exists():
        return None
    model_path = Path(marker_path.read_text(encoding="utf-8").strip())
    return model_path if _is_model_dir_ready(model_path) else None


def _find_any_ready_model(model_cache_dir: Path) -> Optional[Path]:
    active = _read_active_model(model_cache_dir)
    if active:
        return active

    for child in sorted(model_cache_dir.iterdir()):
        if child.is_dir() and _is_model_dir_ready(child):
            return child
    return None


def _download_first_available_model(config: Dict[str, Any], model_cache_dir: Path) -> Path:
    candidate_model_ids = config["model"]["candidate_model_ids"]
    token = os.getenv("HF_TOKEN")

    for model_id in candidate_model_ids:
        local_model_dir = model_cache_dir / _sanitize_repo_id(model_id)
        if _is_model_dir_ready(local_model_dir):
            LOGGER.info("Model cache hit: %s", local_model_dir)
            _write_active_model(model_cache_dir, local_model_dir)
            return local_model_dir

        try:
            LOGGER.info("Downloading model candidate: %s", model_id)
            snapshot_download(
                repo_id=model_id,
                local_dir=str(local_model_dir),
                local_dir_use_symlinks=False,
                token=token,
                resume_download=True,
            )
            if not _is_model_dir_ready(local_model_dir):
                raise RuntimeError(f"Downloaded files are incomplete: {local_model_dir}")

            _write_active_model(model_cache_dir, local_model_dir)
            LOGGER.info("Model downloaded and activated: %s", local_model_dir)
            return local_model_dir
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Failed candidate %s: %s", model_id, exc)

    raise RuntimeError(
        "No model candidate could be downloaded. Check HF permissions/network, "
        "or pre-populate cache/models manually."
    )


def _build_model_kwargs(config: Dict[str, Any], dtype: torch.dtype) -> Dict[str, Any]:
    model_cfg = config["model"]
    kwargs = {
        "device_map": model_cfg.get("device_map", "auto"),
        "torch_dtype": dtype,
        "trust_remote_code": model_cfg.get("trust_remote_code", True),
        "local_files_only": True,
        "low_cpu_mem_usage": model_cfg.get("low_cpu_mem_usage", True),
    }
    if model_cfg.get("attn_implementation"):
        kwargs["attn_implementation"] = model_cfg["attn_implementation"]
    return kwargs


def load_model(config: Dict[str, Any], force_offline: bool = False) -> Tuple[Any, Any, Dict[str, Any]]:
    paths_cfg = config["paths"]
    model_cfg = config["model"]
    runtime_cfg = config.get("runtime", {})

    model_cache_dir = Path(paths_cfg["model_cache_dir"]).resolve()
    model_cache_dir.mkdir(parents=True, exist_ok=True)

    offline_mode = force_offline or runtime_cfg.get("offline", False)
    if offline_mode:
        os.environ["HF_HUB_OFFLINE"] = "1"

    active_model_dir = _find_any_ready_model(model_cache_dir)
    if active_model_dir is None:
        if offline_mode or not model_cfg.get("allow_download", True):
            raise RuntimeError(
                "No cached model found under cache/models and downloading is disabled. "
                "Run once in online mode to prepare cache."
            )
        active_model_dir = _download_first_available_model(config, model_cache_dir)

    dtype = resolve_torch_dtype(model_cfg.get("torch_dtype", "bfloat16"))
    model_kwargs = _build_model_kwargs(config, dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        str(active_model_dir),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(str(active_model_dir), **model_kwargs)
    model.eval()

    metadata = {
        "model_dir": str(active_model_dir),
        "dtype": str(dtype),
        "offline_mode": offline_mode,
    }
    return model, tokenizer, metadata
