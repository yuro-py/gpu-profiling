from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B"
    / "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)

PROMPT_TOKENS = 128
GENERATED_TOKENS = 64


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
    )

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float16,
        local_files_only=True,
    ).to(device).eval()

    prompt = (
        "Explain how GPU inference works, including memory bandwidth, "
        "kernel launches, and autoregressive decoding. "
    ) * 20

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=PROMPT_TOKENS,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    if input_ids.shape[1] != PROMPT_TOKENS:
        raise RuntimeError(
            f"Expected {PROMPT_TOKENS} prompt tokens, "
            f"got {input_ids.shape[1]}."
        )

    print(f"Prompt tokens: {input_ids.shape[1]}")
    print(f"Requested generated tokens: {GENERATED_TOKENS}")

    # Warm up outside the profiled NVTX range.
    print("Warming up...")
    with torch.inference_mode():
        for _ in range(2):
            model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=GENERATED_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()

    print("Warmup complete.")
    print("Starting the NCU-targeted generation range...")

    with torch.inference_mode():
        torch.cuda.synchronize()
        start = time.perf_counter()

        torch.cuda.nvtx.range_push("E5_NCU_GENERATION")
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=GENERATED_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.nvtx.range_pop()

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    generated = output.shape[1] - input_ids.shape[1]
    print(f"Generated tokens: {generated}")
    print(f"Generation wall time: {elapsed:.6f} s")

    if generated != GENERATED_TOKENS:
        raise RuntimeError(
            f"Expected {GENERATED_TOKENS} generated tokens, got {generated}."
        )

    print("E5 workload completed successfully.")


if __name__ == "__main__":
    main()
