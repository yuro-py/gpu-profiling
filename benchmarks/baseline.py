import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# E1: Basic Qwen3-0.6B inference baseline
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RESULT_PATH = ROOT / "experiments" / "results" / "e1_baseline.json"

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_PATH = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
    / "c1899de289a04d12100db370d81485cdf75e47ca"
)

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


def synchronize():
    torch.cuda.synchronize()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(f"Model snapshot not found: {MODEL_PATH}")

    if not (MODEL_PATH / "model.safetensors").is_file():
        raise FileNotFoundError("Cached model weights are missing.")

    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)

    print("=" * 65)
    print("E1: QWEN3-0.6B BASELINE")
    print("=" * 65)
    print(f"GPU: {gpu.name}")
    print(f"VRAM: {gpu.total_memory / 1024**3:.2f} GiB")
    print(f"PyTorch: {torch.__version__}")
    print(f"Transformers: {transformers.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    print(f"Model: {MODEL_ID}")
    print(f"Device: {device}")
    print(f"Dtype: {DTYPE}")
    print()

    # --------------------------------------------------------
    # Load tokenizer and model entirely from local cache.
    # --------------------------------------------------------

    print("[1/5] Loading tokenizer...")
    tokenizer_start = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )

    tokenizer_load_seconds = time.perf_counter() - tokenizer_start

    print(f"Tokenizer loaded in {tokenizer_load_seconds:.3f}s")

    print("[2/5] Loading model...")
    model_start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        torch_dtype=DTYPE,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )

    model = model.to(device)
    model.eval()

    synchronize()
    model_load_seconds = time.perf_counter() - model_start

    print(f"Model loaded in {model_load_seconds:.3f}s")
    print(f"Model dtype: {next(model.parameters()).dtype}")
    print(f"Model device: {next(model.parameters()).device}")

    # --------------------------------------------------------
    # Construct deterministic input with exactly 128 tokens.
    # --------------------------------------------------------

    encoded = tokenizer(
        PROMPT * 30,
        add_special_tokens=False,
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"][:, :PROMPT_TOKENS]

    if input_ids.shape[1] != PROMPT_TOKENS:
        raise RuntimeError(
            f"Expected {PROMPT_TOKENS} prompt tokens, "
            f"got {input_ids.shape[1]}"
        )

    input_ids = input_ids.to(device)
    attention_mask = torch.ones_like(input_ids)

    assert input_ids.shape[0] == BATCH_SIZE

    print()
    print("[3/5] Input configuration validated.")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Prompt tokens: {input_ids.shape[1]}")
    print(f"Generated tokens: {GENERATED_TOKENS}")

    # --------------------------------------------------------
    # Fixed generation configuration.
    # --------------------------------------------------------

    generation_kwargs = {
        "max_new_tokens": GENERATED_TOKENS,
        "min_new_tokens": GENERATED_TOKENS,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
    }

    def inference():
        with torch.inference_mode():
            return model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_kwargs,
            )

    # --------------------------------------------------------
    # Cold inference.
    # --------------------------------------------------------

    print()
    print("[4/5] Running cold inference...")

    torch.cuda.reset_peak_memory_stats(device)
    synchronize()

    start = time.perf_counter()
    cold_output = inference()
    synchronize()
    cold_seconds = time.perf_counter() - start

    cold_generated = cold_output.shape[1] - input_ids.shape[1]

    if cold_generated != GENERATED_TOKENS:
        raise RuntimeError(
            f"Expected {GENERATED_TOKENS} generated tokens, "
            f"got {cold_generated}"
        )

    print(f"Cold inference: {cold_seconds:.4f}s")

    del cold_output

    # --------------------------------------------------------
    # Warmup.
    # --------------------------------------------------------

    print()
    print(f"[5/5] Running {WARMUP_ITERATIONS} warmup iterations...")

    for i in range(WARMUP_ITERATIONS):
        output = inference()
        synchronize()
        del output
        print(f"Warmup {i + 1}/{WARMUP_ITERATIONS}: complete")

    # --------------------------------------------------------
    # Measured iterations.
    # --------------------------------------------------------

    print()
    print(f"Running {MEASURED_ITERATIONS} measured iterations...")

    latencies = []

    for i in range(MEASURED_ITERATIONS):
        synchronize()
        start = time.perf_counter()

        output = inference()

        synchronize()
        elapsed = time.perf_counter() - start

        generated = output.shape[1] - input_ids.shape[1]

        if generated != GENERATED_TOKENS:
            raise RuntimeError(
                f"Iteration {i + 1}: generated {generated} tokens"
            )

        latencies.append(elapsed)
        del output

        print(
            f"Iteration {i + 1:02d}/{MEASURED_ITERATIONS}: "
            f"{elapsed:.4f}s | "
            f"{GENERATED_TOKENS / elapsed:.2f} tokens/s"
        )

    # --------------------------------------------------------
    # Aggregate measurements.
    # --------------------------------------------------------

    mean_latency = statistics.mean(latencies)
    median_latency = statistics.median(latencies)
    std_latency = statistics.stdev(latencies)

    peak_memory = torch.cuda.max_memory_allocated(device)
    reserved_memory = torch.cuda.max_memory_reserved(device)

    free_memory, total_memory = torch.cuda.mem_get_info(device)

    result = {
        "experiment": "E1",
        "name": "Basic Qwen3 inference baseline",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_ID,
        "model_snapshot": str(MODEL_PATH),
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": gpu.name,
            "gpu_compute_capability": list(gpu.major_minor)
            if hasattr(gpu, "major_minor")
            else [gpu.major, gpu.minor],
            "gpu_total_memory_bytes": total_memory,
        },
        "configuration": {
            "dtype": str(DTYPE),
            "batch_size": BATCH_SIZE,
            "prompt_tokens": PROMPT_TOKENS,
            "generated_tokens": GENERATED_TOKENS,
            "warmup_iterations": WARMUP_ITERATIONS,
            "measured_iterations": MEASURED_ITERATIONS,
            "do_sample": False,
            "use_cache": True,
            "profiling_enabled": False,
        },
        "loading": {
            "tokenizer_seconds": tokenizer_load_seconds,
            "model_seconds": model_load_seconds,
        },
        "measurements": {
            "cold_inference_seconds": cold_seconds,
            "iteration_latencies_seconds": latencies,
            "mean_latency_seconds": mean_latency,
            "median_latency_seconds": median_latency,
            "std_latency_seconds": std_latency,
            "mean_throughput_generated_tokens_per_second":
                GENERATED_TOKENS / mean_latency,
            "median_throughput_generated_tokens_per_second":
                GENERATED_TOKENS / median_latency,
            "peak_gpu_allocated_bytes": peak_memory,
            "peak_gpu_reserved_bytes": reserved_memory,
            "free_gpu_memory_after_benchmark_bytes": free_memory,
        },
    }

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")

    print()
    print("=" * 65)
    print("E1 BASELINE SUMMARY")
    print("=" * 65)
    print(f"Mean latency: {mean_latency:.4f}s")
    print(f"Median latency: {median_latency:.4f}s")
    print(f"Std deviation: {std_latency:.4f}s")
    print(
        "Mean throughput: "
        f"{GENERATED_TOKENS / mean_latency:.2f} tokens/s"
    )
    print(f"Peak allocated VRAM: {peak_memory / 1024**2:.2f} MiB")
    print(f"Peak reserved VRAM: {reserved_memory / 1024**2:.2f} MiB")
    print(f"Results saved: {RESULT_PATH}")


if __name__ == "__main__":
    main()
