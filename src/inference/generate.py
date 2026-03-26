import time
from typing import Any, Dict

import torch


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> Dict[str, Any]:
    if not prompt:
        raise ValueError("prompt cannot be empty")

    model_device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p

    with torch.inference_mode():
        start_time = time.perf_counter()
        output_ids = model.generate(**inputs, **generation_kwargs)
        elapsed_sec = time.perf_counter() - start_time

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0][prompt_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return {
        "generated_text": generated_text,
        "full_text": full_text,
        "elapsed_sec": elapsed_sec,
        "num_generated_tokens": int(generated_ids.shape[0]),
    }
