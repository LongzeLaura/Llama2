from pathlib import Path
from typing import Any, Dict, Tuple

from datasets import DownloadConfig, load_dataset


def load_text_dataset(config: Dict[str, Any], force_offline: bool = False):
    dataset_cfg = config["dataset"]
    runtime_cfg = config.get("runtime", {})
    paths_cfg = config["paths"]

    dataset_cache_dir = Path(paths_cfg["dataset_cache_dir"]).resolve()
    dataset_cache_dir.mkdir(parents=True, exist_ok=True)

    offline_mode = force_offline or runtime_cfg.get("offline", False)
    download_config = DownloadConfig(local_files_only=offline_mode)

    local_jsonl_path = dataset_cfg.get("local_jsonl_path")
    if local_jsonl_path:
        local_file = Path(local_jsonl_path).expanduser().resolve()
        if not local_file.exists():
            raise FileNotFoundError(f"Local dataset file not found: {local_file}")

        dataset = load_dataset(
            path="json",
            data_files=str(local_file),
            split=dataset_cfg.get("split", "train"),
            cache_dir=str(dataset_cache_dir),
            streaming=dataset_cfg.get("streaming", False),
            download_config=download_config,
        )
        return dataset

    dataset = load_dataset(
        path=dataset_cfg["name"],
        name=dataset_cfg.get("subset"),
        split=dataset_cfg.get("split", "train"),
        cache_dir=str(dataset_cache_dir),
        streaming=dataset_cfg.get("streaming", False),
        download_config=download_config,
    )
    return dataset


def get_contiguous_text_window(
    dataset,
    tokenizer,
    text_column: str,
    max_length: int,
    start_index: int = 0,
) -> Tuple[str, Dict[str, int]]:
    if max_length <= 0:
        raise ValueError("max_length must be > 0")

    eos_id = tokenizer.eos_token_id
    token_buffer = []
    idx = max(0, start_index)
    end_index = idx

    while len(token_buffer) < max_length and idx < len(dataset):
        text = dataset[idx].get(text_column)
        idx += 1
        if not text:
            continue

        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            continue

        token_buffer.extend(ids)
        if eos_id is not None:
            token_buffer.append(eos_id)
        end_index = idx - 1

    if not token_buffer:
        raise RuntimeError("Unable to build text window from dataset. Check split/text column.")

    window_ids = token_buffer[:max_length]
    window_text = tokenizer.decode(window_ids, skip_special_tokens=True)
    info = {
        "start_index": start_index,
        "end_index": end_index,
        "num_tokens": len(window_ids),
    }
    return window_text, info
