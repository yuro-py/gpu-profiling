from pathlib import Path
import gc
import json
import statistics
import time
from datetime import datetime, timezone

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B"
    / "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)

BATCH_SIZES = [1, 2, 4]
PROMPT_LENGTHS = [64, 128, 256]
MAX_NEW_TOKENS = 64
WARMUP_ITERATIONS = 2
MEASURED_ITERATIONS = 5

RESULT_PATH = Path("experiments/results/e8_scaling.json")


def synchronize():
    torch.cuda.synchronize()


def build_prompt(tokenizer, prompt_tokens, batch_size, device):
    prompt = (
        "GPU inference performance depends on memory bandwidth, "
        "kernel execution, scheduling, and efficient use of the KV cache. "
    ) * 40

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=prompt_tokens,
    )

    single_ids = encoded["input_ids"]

    if single_ids.shape[1] != prompt_tokens:
        raise RuntimeError(
            f"Expected {prompt_tokens} prompt tokens, "
            f"got {single_ids.shape[1]}."
        )

    input_ids = single_ids.to(device).repeat(batch_size, 1)
    attention_mask = torch.ones_like(input_ids)

    return input_ids, attention_mask


def run_generation(model, tokenizer, input_ids, attention_mask):
    return model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )


def run_configuration(
    model,
    tokenizer,
    batch_size,
    prompt_tokens,
    device,
):
    print(
        f"\nConfiguration: batch={batch_size}, "
        f"prompt={prompt_tokens}"
    )

    input_ids, attention_mask = build_prompt(
        tokenizer,
        prompt_tokens,
        batch_size,
        device,
    )

    try:
        with torch.inference_mode():
            for warmup in range(WARMUP_ITERATIONS):
                output = run_generation(
                    model, tokenizer, input_ids, attention_mask
                )
                synchronize()
                del output
                print(
                    f"  Warmup {warmup + 1}/"
                    f"{WARMUP_ITERATIONS} complete"
                )

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            latencies = []
            generated_tokens = []

            for iteration in range(MEASURED_ITERATIONS):
                synchronize()
                start = time.perf_counter()

                output = run_generation(
                    model, tokenizer, input_ids, attention_mask
                )

                synchronize()
                elapsed = time.perf_counter() - start

                generated = output.shape[1] - prompt_tokens
                if generated <= 0:
                    raise RuntimeError(
                        "Generation returned no new tokens."
                    )

                latencies.append(elapsed)
                generated_tokens.append(generated)

                print(
                    f"  Iteration {iteration + 1}/"
                    f"{MEASURED_ITERATIONS} | "
                    f"{elapsed:.4f}s | "
                    f"{generated} tokens per sequence"
                )

                del output

            peak_allocated = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)

        mean_latency = statistics.mean(latencies)
        median_latency = statistics.median(latencies)
        mean_generated = statistics.mean(generated_tokens)

        aggregate_tps = (
            batch_size * mean_generated / mean_latency
        )
        per_sequence_tps = mean_generated / mean_latency

        return {
            "status": "success",
            "batch_size": batch_size,
            "prompt_tokens": prompt_tokens,
            "max_new_tokens": MAX_NEW_TOKENS,
            "generated_tokens_per_sequence": generated_tokens,
            "latencies_seconds": latencies,
            "mean_latency_seconds": mean_latency,
            "median_latency_seconds": median_latency,
            "mean_aggregate_tokens_per_second": aggregate_tps,
            "mean_per_sequence_tokens_per_second": per_sequence_tps,
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
        }

    except torch.cuda.OutOfMemoryError as exc:
        print("  CUDA OUT OF MEMORY — recording failed configuration.")
        del input_ids, attention_mask
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "status": "oom",
            "batch_size": batch_size,
            "prompt_tokens": prompt_tokens,
            "error": str(exc).splitlines()[0],
        }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda:0")

    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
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

    print("\nE8 CONFIGURATION")
    print(f"Batch sizes: {BATCH_SIZES}")
    print(f"Prompt lengths: {PROMPT_LENGTHS}")
    print(f"Maximum new tokens: {MAX_NEW_TOKENS}")
    print(f"Warmups per configuration: {WARMUP_ITERATIONS}")
    print(f"Measured iterations: {MEASURED_ITERATIONS}")

    results = []

    for batch_size in BATCH_SIZES:
        for prompt_tokens in PROMPT_LENGTHS:
            result = run_configuration(
                model,
                tokenizer,
                batch_size,
                prompt_tokens,
                device,
            )
            results.append(result)

            RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
            RESULT_PATH.write_text(
                json.dumps(
                    {
                        "experiment": "E8",
                        "name": "Batch size and sequence length scaling",
                        "timestamp_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "model": "Qwen/Qwen3-0.6B",
                        "gpu": torch.cuda.get_device_name(device),
                        "pytorch": torch.__version__,
                        "cuda_runtime": torch.version.cuda,
                        "dtype": "float16",
                        "results": results,
                    },
                    indent=2,
                )
            )

            gc.collect()
            torch.cuda.empty_cache()

    print("\nE8 SUMMARY")
    for result in results:
        if result["status"] != "success":
            print(
                f"batch={result['batch_size']} "
                f"prompt={result['prompt_tokens']} "
                f"status={result['status']}"
            )
            continue

        print(
            f"batch={result['batch_size']} "
            f"prompt={result['prompt_tokens']} | "
            f"latency={result['mean_latency_seconds']:.4f}s | "
            f"aggregate={result['mean_aggregate_tokens_per_second']:.2f} "
            f"tok/s | "
            f"per-sequence="
            f"{result['mean_per_sequence_tokens_per_second']:.2f} "
            f"tok/s"
        )

    print(f"\nResults saved: {RESULT_PATH.resolve()}")


if __name__ == "__main__":
    main()
