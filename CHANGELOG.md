# Changelog

## 2026-03-26

### Added
- Added local JSONL dataset loading support in [src/data/dataset_loader.py](src/data/dataset_loader.py):
  - New optional config key `dataset.local_jsonl_path`.
  - If provided, loader uses `datasets` JSON backend (`path=json`, `data_files=<local_jsonl_path>`).
- Added path normalization for `dataset.local_jsonl_path` in [src/main.py](src/main.py).
- Added GPU idle selection in [scripts/run_inference.sh](scripts/run_inference.sh):
  - Auto-detects idle GPU when `CUDA_VISIBLE_DEVICES` is not preset.
  - Exits when no idle GPU is available.
  - Chooses the idle GPU with the lowest memory usage.
  - Supports configurable thresholds via env vars:
    - `GPU_IDLE_MEM_MB` (default: `256`)
    - `GPU_IDLE_UTIL_PCT` (default: `5`)

### Changed
- Updated dataset config in [configs/config.yaml](configs/config.yaml):
  - Switched to local JSON dataset mode.
  - Set `dataset.local_jsonl_path` to `./cache/datasets/openwebtext/openwebtext_local.jsonl`.
  - Updated split to `train[:1000]` for local JSONL smoke testing.

### Environment / Dependencies
- Installed missing runtime dependencies in `/home/lzliu/venvs/tda/bin/python`:
  - `sentencepiece`
  - `protobuf`
  - `tiktoken`

### Validation
- Smoke test succeeded in offline mode on GPU:
  - Command: `PYTHONPATH=src /home/lzliu/venvs/tda/bin/python src/main.py --config configs/config.yaml --offline`
  - Device logged as CUDA (`NVIDIA A100-SXM4-80GB`).
  - Model loaded from local cache and text generation completed.
