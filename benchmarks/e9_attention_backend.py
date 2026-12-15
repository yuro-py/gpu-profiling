import gc
import json
import platform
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

RESULT_PATH = ROOT / "experiments/results/e9_attention_backend.json"

BATCH_SIZE = 1
PROMPT_TOKENS = 128
GENERATED_TOKENS = 64
WARMUP_ITERATIONS = 3
MEASURED_ITERATIONS = 10
DTYPE = torch.float16

PROMPT = (
    "Explain how modern GPU architectures execute neural network "
    "inference, including matrix multiplication, memory transfers, "
    "parallel computation, and autoregressive token generation. "
)

BACKENDS = ["sdpa", "eager"]


def synchronize():
    torch.cuda.synchronize()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(f"Model snapshot missing: {MODEL_PATH}")

    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)

    print("=" * 65)
    print("E9: ATTENTION BACKEND COMPARISON")
    print("=" * 65)
    print(f"GPU: {gpu.name}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Transformers: {transformers.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    encoded = tokenizer(
        PROMPT * 30,
        add_special_tokens=False,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"][:, :PROMPT_TOKENS].to(device)

    if input_ids.shape[1] != PROMPT_TOKENS:
        raise RuntimeError(
            f"Expected {PROMPT_TOKENS} prompt tokens, "
            f"got {input_ids.shape[1]}"
        )

    attention_mask = torch.ones_like(input_ids)

    generation_kwargs = {
        "max_new_tokens": GENERATED_TOKENS,
        "min_new_tokens": GENERATED_TOKENS,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
    }

    results = []

    for backend in BACKENDS:
        print(f"\n{'=' * 65}")
        print(f"BACKEND: {backend.upper()}")
        print("=" * 65)

        print("Loading model...")
        model_start = time.perf_counter()

        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_PATH),
            dtype=DTYPE,
            attn_implementation=backend,
            local_files_only=True,
            low_cpu_mem_usage=True,
        ).to(device)

        model.eval()
        synchronize()

        model_load_seconds = time.perf_counter() - model_start

        resolved_backend = model.config._attn_implementation
        print(f"Resolved backend: {resolved_backend}")
        print(f"Model load time: {model_load_seconds:.3f}s")

        if resolved_backend != backend:
            raise RuntimeError(
                f"Requested {backend}, resolved {resolved_backend}"
            )

        def inference():
            return model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_kwargs,
            )

        print(f"\nRunning {WARMUP_ITERATIONS} warmups...")

        with torch.inference_mode():
            for i in range(WARMUP_ITERATIONS):
                output = inference()
                synchronize()

                generated = output.shape[1] - PROMPT_TOKENS
                if generated != GENERATED_TOKENS:
                    raise RuntimeError(
                        f"Warmup generated {generated} tokens."
                    )

                del output
                print(f"Warmup {i + 1}/{WARMUP_ITERATIONS}: complete")

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            latencies = []

            print(f"\nRunning {MEASURED_ITERATIONS} measured iterations...")

            for i in range(MEASURED_ITERATIONS):
                synchronize()
                start = time.perf_counter()

                output = inference()

                synchronize()
                elapsed = time.perf_counter() - start

                generated = output.shape[1] - PROMPT_TOKENS
                if generated != GENERATED_TOKENS:
                    raise RuntimeError(
                        f"Iteration {i + 1} generated {generated} tokens."
                    )

                latencies.append(elapsed)

                print(
                    f"Iteration {i + 1:02d}/{MEASURED_ITERATIONS}: "
                    f"{elapsed:.4f}s | "
                    f"{GENERATED_TOKENS / elapsed:.2f} tok/s"
                )

                del output

        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)

        mean_latency = statistics.mean(latencies)
        median_latency = statistics.median(latencies)
        std_latency = statistics.stdev(latencies)

        result = {
            "backend": backend,
            "resolved_backend": resolved_backend,
            "model_load_seconds": model_load_seconds,
            "batch_size": BATCH_SIZE,
            "prompt_tokens": PROMPT_TOKENS,
            "generated_tokens": GENERATED_TOKENS,
            "warmup_iterations": WARMUP_ITERATIONS,
            "measured_iterations": MEASURED_ITERATIONS,
            "latencies_seconds": latencies,
            "mean_latency_seconds": mean_latency,
            "median_latency_seconds": median_latency,
            "std_latency_seconds": std_latency,
            "mean_tokens_per_second": GENERATED_TOKENS / mean_latency,
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
        }

        results.append(result)

        print(f"\n{backend.upper()} SUMMARY")
        print(f"Mean latency: {mean_latency:.4f}s")
        print(f"Median latency: {median_latency:.4f}s")
        print(f"Mean throughput: {result['mean_tokens_per_second']:.2f} tok/s")
        print(f"Peak allocated: {peak_allocated / 1024**2:.2f} MiB")
        print(f"Peak reserved: {peak_reserved / 1024**2:.2f} MiB")

        del model
        gc.collect()
        torch.cuda.empty_cache()
        synchronize()

    sdpa = next(r for r in results if r["backend"] == "sdpa")
    eager = next(r for r in results if r["backend"] == "eager")

    latency_change = (
        (eager["mean_latency_seconds"] - sdpa["mean_latency_seconds"])
        / sdpa["mean_latency_seconds"]
    ) * 100

    summary = {
        "experiment": "E9",
        "name": "SDPA versus eager attention backend comparison",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "Qwen/Qwen3-0.6B",
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": gpu.name,
        },
        "dtype": "float16",
        "configuration": {
            "batch_size": BATCH_SIZE,
            "prompt_tokens": PROMPT_TOKENS,
            "generated_tokens": GENERATED_TOKENS,
            "warmup_iterations": WARMUP_ITERATIONS,
            "measured_iterations": MEASURED_ITERATIONS,
        },
        "results": results,
        "comparison": {
            "eager_latency_change_vs_sdpa_percent": latency_change,
            "interpretation": (
                "Positive means eager is slower than SDPA; "
                "negative means eager is faster."
            ),
        },
    }

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 65)
    print("E9 COMPARISON")
    print("=" * 65)
    print(f"SDPA mean latency: {sdpa['mean_latency_seconds']:.4f}s")
    print(f"Eager mean latency: {eager['mean_latency_seconds']:.4f}s")
    print(f"Eager latency change vs SDPA: {latency_change:+.2f}%")
    print(f"\nResults saved: {RESULT_PATH}")


if __name__ == "__main__":
    main()
