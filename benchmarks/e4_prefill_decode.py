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

PROMPT_TOKENS = 128
GENERATED_TOKENS = 64
DECODE_STEPS = GENERATED_TOKENS - 1
WARMUP = 2
ITERATIONS = 5

PROMPT = (
    "Explain how modern GPU architectures execute neural network "
    "inference, including matrix multiplication, memory transfers, "
    "parallel computation, and autoregressive token generation. "
)


def timed_phase(name, function):
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    wall_start = time.perf_counter()
    start_event.record()

    torch.cuda.nvtx.range_push(name)
    try:
        result = function()
    finally:
        torch.cuda.nvtx.range_pop()

    end_event.record()
    torch.cuda.synchronize()

    wall_seconds = time.perf_counter() - wall_start
    cuda_seconds = start_event.elapsed_time(end_event) / 1000.0

    return result, {
        "wall_seconds": wall_seconds,
        "cuda_event_seconds": cuda_seconds,
    }


def run_phases(model, input_ids):
    attention_mask = torch.ones_like(input_ids)

    # PREFILL: Process all 128 prompt tokens in one forward pass.
    def prefill():
        return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )

    prefill_output, prefill_timing = timed_phase(
        "E4_PREFILL", prefill
    )

    past_key_values = prefill_output.past_key_values
    next_token = prefill_output.logits[:, -1, :].argmax(
        dim=-1, keepdim=True
    )

    del prefill_output

    # DECODE: Process one token per forward pass, reusing the KV cache.
    def decode():
        nonlocal past_key_values, next_token, attention_mask

        for step in range(DECODE_STEPS):
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones(
                        (attention_mask.shape[0], 1),
                        dtype=attention_mask.dtype,
                        device=attention_mask.device,
                    ),
                ],
                dim=1,
            )

            cache_position = torch.tensor(
                [PROMPT_TOKENS + step],
                dtype=torch.long,
                device=input_ids.device,
            )

            output = model(
                input_ids=next_token,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                use_cache=True,
                return_dict=True,
            )

            past_key_values = output.past_key_values
            next_token = output.logits[:, -1, :].argmax(
                dim=-1, keepdim=True
            )

        return next_token

    _, decode_timing = timed_phase("E4_DECODE", decode)

    return {
        "prefill": prefill_timing,
        "decode": decode_timing,
        "generated_tokens": GENERATED_TOKENS,
        "decode_forward_passes": DECODE_STEPS,
    }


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

    input_ids = encoded["input_ids"][:, :PROMPT_TOKENS].to("cuda:0")

    if input_ids.shape[1] != PROMPT_TOKENS:
        raise RuntimeError("Incorrect prompt length")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Prompt tokens: {PROMPT_TOKENS}")
    print(f"Generated tokens: {GENERATED_TOKENS}")
    print(f"Decode forward passes: {DECODE_STEPS}")

    print("\nRunning warmup...")
    for i in range(WARMUP):
        result = run_phases(model, input_ids)
        assert result["generated_tokens"] == GENERATED_TOKENS
        print(f"Warmup {i + 1}/{WARMUP} complete")

    results = []

    print("\nStarting measured iterations...")

    for i in range(ITERATIONS):
        result = run_phases(model, input_ids)
        results.append(result)

        prefill = result["prefill"]
        decode = result["decode"]

        print(
            f"Iteration {i + 1}/{ITERATIONS} | "
            f"Prefill: {prefill['wall_seconds']:.4f}s | "
            f"Decode: {decode['wall_seconds']:.4f}s | "
            f"Total: "
            f"{prefill['wall_seconds'] + decode['wall_seconds']:.4f}s"
        )

    def mean_phase(phase, metric):
        return statistics.mean(
            item[phase][metric] for item in results
        )

    summary = {
        "mean_prefill_wall_seconds": mean_phase("prefill", "wall_seconds"),
        "mean_prefill_cuda_event_seconds": mean_phase(
            "prefill", "cuda_event_seconds"
        ),
        "mean_decode_wall_seconds": mean_phase("decode", "wall_seconds"),
        "mean_decode_cuda_event_seconds": mean_phase(
            "decode", "cuda_event_seconds"
        ),
    }

    summary["mean_total_phase_wall_seconds"] = (
        summary["mean_prefill_wall_seconds"]
        + summary["mean_decode_wall_seconds"]
    )

    summary["mean_decode_seconds_per_token"] = (
        summary["mean_decode_wall_seconds"] / DECODE_STEPS
    )

    summary["decode_tokens_per_second"] = (
        DECODE_STEPS / summary["mean_decode_wall_seconds"]
    )

    report = {
        "experiment": "E4",
        "name": "Prefill versus decode profiling",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "configuration": {
            "model": "Qwen/Qwen3-0.6B",
            "dtype": "float16",
            "batch_size": 1,
            "prompt_tokens": PROMPT_TOKENS,
            "generated_tokens": GENERATED_TOKENS,
            "decode_forward_passes": DECODE_STEPS,
            "warmup_iterations": WARMUP,
            "measured_iterations": ITERATIONS,
        },
        "measurements": results,
        "summary": summary,
        "methodology": (
            "Explicit model forward pass for prefill followed by "
            "autoregressive one-token forward passes using the KV cache. "
            "Prefill and decode are measured separately with CUDA events "
            "and wall-clock timers. The first generated token is produced "
            "during prefill; decode performs the remaining 63 forward passes."
        ),
        "limitations": (
            "This explicit forward-pass implementation is not identical "
            "to Hugging Face generate(). Do not compare its total latency "
            "directly against the E1 generate() baseline."
        ),
    }

    output_path = ROOT / "experiments/results/e4_prefill_decode.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\nE4 SUMMARY")
    for key, value in summary.items():
        print(f"{key}: {value:.6f}")

    print(f"\nResults saved: {output_path}")


if __name__ == "__main__":
    main()
