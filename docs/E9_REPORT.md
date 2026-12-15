# E9 — Attention Backend Comparison

## Objective

Compare PyTorch SDPA and eager attention for Qwen3-0.6B inference
using the E1 baseline workload.

## Environment

- GPU: NVIDIA GeForce RTX 2050
- PyTorch: 2.15.0+cu132
- Transformers: 5.27.1
- CUDA runtime: 13.2
- Precision: FP16

## Configuration

- Batch size: 1
- Prompt length: 128 tokens
- Generated tokens: 64
- Warmup iterations: 3
- Measured iterations: 10
- Generation: greedy, use_cache=True
- Timing: wall-clock with CUDA synchronization
- Model loading excluded from inference measurements

## Results

| Metric | SDPA | Eager |
|---|---:|---:|
| Mean latency | 1.0623 s | 1.1583 s |
| Median latency | 1.0609 s | 1.1556 s |
| Mean throughput | 60.24 tok/s | 55.25 tok/s |
| Latency standard deviation | 0.0060 s | 0.0171 s |
| Peak allocated memory | 1167.37 MiB | 1168.59 MiB |
| Peak reserved memory | 1186 MiB | 1188 MiB |

Eager latency increase relative to SDPA: 9.03%.

## Findings

1. The default model configuration already resolves to SDPA.
2. Explicit SDPA reproduces the existing default backend.
3. Eager attention is approximately 9.03% slower in this workload.
4. Peak allocated and reserved memory are nearly identical.
5. E9 provides evidence to retain SDPA rather than switch to eager.

## Comparison With E1

E1 baseline mean latency: 1.0683 seconds.

E9 SDPA mean latency: 1.0623 seconds.

The E9 SDPA measurement is approximately 0.56% faster than E1.
This is consistent with the original baseline and does not establish
a new implementation speedup.

## Limitations

- SDPA was measured before eager, so backend order was not randomized.
- Thermal and GPU clock-state effects may influence the comparison.
- Only one GPU, model, and workload configuration were tested.
- This experiment compares attention backends; it does not optimize
  the GEMV-heavy decode path identified in E6.
- Results should not be generalized to other models or GPUs.

## Artifacts

- Script: benchmarks/e9_attention_backend.py
- Results: experiments/results/e9_attention_backend.json

## Conclusion

SDPA is the better of the two tested backends for this workload.
The original E1 baseline already used SDPA, so no backend change
is accepted as a new optimization.

E9 completes the planned experiment sequence as a backend comparison
and provides a negative-control result: eager attention regresses
performance relative to the existing baseline.
