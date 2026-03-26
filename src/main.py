import argparse
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

from data.dataset_loader import get_contiguous_text_window, load_text_dataset
from inference.generate import generate_text
from models.llama_loader import load_model
from utils.device import get_device_summary


LOGGER = logging.getLogger(__name__)


def read_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def normalize_paths(config: Dict[str, Any]) -> Dict[str, Any]:
    root = resolve_project_root()
    config["paths"]["model_cache_dir"] = str((root / config["paths"]["model_cache_dir"]).resolve())
    config["paths"]["dataset_cache_dir"] = str((root / config["paths"]["dataset_cache_dir"]).resolve())
    local_jsonl_path = config.get("dataset", {}).get("local_jsonl_path")
    if local_jsonl_path:
        config["dataset"]["local_jsonl_path"] = str((root / local_jsonl_path).resolve())
    return config


def run_pipeline(config: Dict[str, Any], force_offline: bool = False) -> None:
    runtime_cfg = config.get("runtime", {})
    inference_cfg = config["inference"]
    dataset_cfg = config["dataset"]

    offline_mode = force_offline or runtime_cfg.get("offline", False)
    if offline_mode:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    set_seed(int(runtime_cfg.get("seed", 42)))

    device_info = get_device_summary()
    LOGGER.info("Device: %s", device_info)
    LOGGER.info("Offline mode: %s", offline_mode)

    model, tokenizer, model_meta = load_model(config, force_offline=offline_mode)
    LOGGER.info("Loaded model from: %s", model_meta["model_dir"])
    LOGGER.info("Model dtype: %s", model_meta["dtype"])

    dataset = load_text_dataset(config, force_offline=offline_mode)
    LOGGER.info("Dataset loaded: %s/%s", dataset_cfg["name"], dataset_cfg.get("subset"))

    prompt = inference_cfg.get("prompt")
    if not prompt:
        prompt, window_info = get_contiguous_text_window(
            dataset=dataset,
            tokenizer=tokenizer,
            text_column=dataset_cfg.get("text_column", "text"),
            max_length=int(dataset_cfg.get("max_length", 2048)),
            start_index=int(dataset_cfg.get("sample_start_index", 0)),
        )
        LOGGER.info("Prompt built from dataset window: %s", window_info)

    result = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=int(inference_cfg.get("max_new_tokens", 128)),
        do_sample=bool(inference_cfg.get("do_sample", False)),
        temperature=float(inference_cfg.get("temperature", 1.0)),
        top_p=float(inference_cfg.get("top_p", 1.0)),
    )

    print("\n===== Prompt (first 500 chars) =====")
    print(prompt[:500])
    print("\n===== Generated Text =====")
    print(result["generated_text"])
    print("\n===== Profiler =====")
    print(
        f"elapsed_sec={result['elapsed_sec']:.3f}, "
        f"num_generated_tokens={result['num_generated_tokens']}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline LLaMA2 inference project")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force offline mode (HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = read_config(args.config)
    setup_logging(cfg.get("runtime", {}).get("log_level", "INFO"))
    cfg = normalize_paths(cfg)
    run_pipeline(cfg, force_offline=args.offline)


if __name__ == "__main__":
    main()
