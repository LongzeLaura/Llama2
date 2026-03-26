import torch


DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    if not dtype_name:
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32

    normalized = dtype_name.strip().lower()
    if normalized not in DTYPE_MAP:
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    dtype = DTYPE_MAP[normalized]

    if dtype == torch.bfloat16 and not torch.cuda.is_available():
        return torch.float32
    return dtype


def get_device_summary() -> dict:
    if not torch.cuda.is_available():
        return {
            "device": "cpu",
            "cuda_available": False,
            "gpu_name": "N/A",
            "gpu_count": 0,
        }

    gpu_index = torch.cuda.current_device()
    return {
        "device": "cuda",
        "cuda_available": True,
        "gpu_name": torch.cuda.get_device_name(gpu_index),
        "gpu_count": torch.cuda.device_count(),
    }
