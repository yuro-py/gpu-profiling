import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
    / "c1899de289a04d12100db370d81485cdf75e47ca"
)

WARMUP = 2
ITERATIONS = 5
PROMPT_TOKENS = 128
GENERATED_TOKENS = 64

PROMPT = (
    "Explain how modern GPU architectures execute neural network "
    "inference, including matrix multiplication, memory transfers, "
    "parallel computation, and autoregressive token generation. "
)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.float16,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to("cuda:0").eval()

    encoded = tokenizer(
        PROMPT * 30,
        add_special_tokens=False,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"][:, :PROMPT_TOKENS].cuda()
    attention_mask = torch.ones_like(input_ids)

    kwargs = {
        "attention_mask": attention_mask,
        "max_new_tokens": GENERATED_TOKENS,
        "min_new_tokens": GENERATED_TOKENS,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
    }

    def generate():
        with torch.inference_mode():
            return model.generate(input_ids=input_ids, **kwargs)

    print("Running warmup...")
    for i in range(WARMUP):
        output = generate()
        torch.cuda.synchronize()
        assert output.shape[1] - PROMPT_TOKENS == GENERATED_TOKENS
        del output
        print(f"Warmup {i + 1}/{WARMUP} complete")

    results = []

    print("\nStarting E3 measurements...")

    for i in range(ITERATIONS):
        torch.cuda.synchronize()

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        wall_start = time.perf_counter()
        start_event.record()

        range_name = f"E3_GENERATION_ITER_{i + 1:02d}"
        torch.cuda.nvtx.range_push(range_name)

        try:
            output = generate()
        finally:
            torch.cuda.nvtx.range_pop()

        end_event.record()
        torch.cuda.synchronize()

        wall_seconds = time.perf_counter() - wall_start
        gpu_seconds = start_event.elapsed_time(end_event) / 1000.0

        generated = output.shape[1] - PROMPT_TOKENS
        if generated != GENERATED_TOKENS:
            raise RuntimeError(f"Unexpected generated token count: {generated}")

        result = {
            "iteration": i + 1,
            "wall_seconds": wall_seconds,
            "cuda_event_seconds": gpu_seconds,
            "diagnostic_residual_seconds": wall_seconds - gpu_seconds,
            "wall_tokens_per_second": GENERATED_TOKENS / wall_seconds,
        }
        results.append(result)

        print(
            f"Iteration {i + 1}/{ITERATIONS} | "
            f"Wall: {wall_seconds:.4f}s | "
            f"CUDA events: {gpu_seconds:.4f}s | "
            f"Residual: {wall_seconds - gpu_seconds:.4f}s"
        )

        del output

    wall_values = [r["wall_seconds"] for r in results]
    gpu_values = [r["cuda_event_seconds"] for r in results]
    residual_values = [r["diagnostic_residual_seconds"] for r in results]

    report = {
        "experiment": "E3",
        "name": "CPU overhead versus GPU execution",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "configuration": {
            "dtype": "float16",
            "batch_size": 1,
            "prompt_tokens": PROMPT_TOKENS,
            "generated_tokens": GENERATED_TOKENS,
            "warmup_iterations": WARMUP,
            "measured_iterations": ITERATIONS,
        },
        "measurements": results,
        "summary": {
            "mean_wall_seconds": statistics.mean(wall_values),
            "mean_cuda_event_seconds": statistics.mean(gpu_values),
            "mean_diagnostic_residual_seconds": statistics.mean(residual_values),
            "mean_wall_tokens_per_second":
                GENERATED_TOKENS / statistics.mean(wall_values),
        },
        "interpretation_warning": (
            "Wall time minus CUDA event time is a diagnostic residual, "
            "not a direct measurement of CPU overhead. Host and GPU "
            "execution may overlap."
        ),
    }

    output_path = ROOT / "experiments/results/e3_cpu_gpu.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\nE3 SUMMARY")
    print(f"Mean wall time: {statistics.mean(wall_values):.4f}s")
    print(f"Mean CUDA event time: {statistics.mean(gpu_values):.4f}s")
    print(f"Mean diagnostic residual: {statistics.mean(residual_values):.4f}s")
    print(f"Results saved: {output_path}")


if __name__ == "__main__":
    main()
