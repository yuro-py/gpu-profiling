# E1 — Basic Qwen3 Inference

## Objective

Load Qwen3-0.6B using local Hugging Face weights and establish a
reproducible, unprofiled PyTorch inference baseline on an NVIDIA RTX 2050.

## Environment

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 2050 |
| GPU memory | 3.70 GiB reported by PyTorch |
| NVIDIA driver | 620.85.02 |
| PyTorch | 2.15.0+cu132 |
| PyTorch CUDA runtime | 13.2 |
| Python | 3.12.16 |
| Transformers | 5.27.1 |
| Nsight Systems | 2026.5.2 |
| Nsight Compute | 2026.4.0 |
| Model | Qwen/Qwen3-0.6B |
| Model dtype | FP16 |
| Model loading | Local Hugging Face cache, offline mode |

## Configuration

| Parameter | Value |
|---|---:|
| Batch size | 1 |
| Prompt tokens | 128 |
| Generated tokens | 64 |
| Warmup iterations | 3 |
| Measured iterations | 10 |
| Sampling | Disabled (greedy decoding) |
| KV cache | Enabled |
| Profiling | Disabled |
| CUDA synchronization | Before and after each measured iteration |

## Model loading

| Measurement | Result |
|---|---:|
| Tokenizer loading | 0.269 s |
| Model loading | 2.010 s |
| Cold inference | 1.4025 s |

## Measured results

| Iteration | Latency (s) | Throughput (tokens/s) |
|---:|---:|---:|
| 1 | 1.0582 | 60.48 |
| 2 | 1.0647 | 60.11 |
| 3 | 1.0604 | 60.36 |
| 4 | 1.1251 | 56.88 |
| 5 | 1.0732 | 59.64 |
| 6 | 1.0540 | 60.72 |
| 7 | 1.0549 | 60.67 |
| 8 | 1.0550 | 60.66 |
| 9 | 1.0627 | 60.22 |
| 10 | 1.0748 | 59.55 |

## Aggregate results

| Metric | Result |
|---|---:|
| Mean latency | 1.0683 s |
| Median latency | 1.0616 s |
| Standard deviation | 0.0213 s |
| Mean end-to-end generation throughput | 59.91 tokens/s |
| Peak allocated GPU memory | 1167.37 MiB |
| Peak reserved GPU memory | 1186.00 MiB |

Throughput is calculated as 64 generated tokens divided by the
complete measured generation latency.

## Observations

1. All ten measured iterations completed successfully.
2. Every measured iteration generated exactly 64 tokens.
3. The model ran on CUDA device 0 using FP16.
4. Peak allocated GPU memory was approximately 1.14 GiB.
5. Iteration 4 was slower than the other measured iterations.
6. The cold inference was slower than the warmed measured iterations.

## Interpretation and limitations

This experiment establishes the unprofiled end-to-end generation
baseline for the specified hardware and configuration.

The measurements do not independently establish:
- CPU versus GPU execution time.
- Prefill versus decode latency.
- GPU kernel execution time.
- Whether the workload is memory-bound, compute-bound or launch-bound.
- SM utilization, occupancy or memory bandwidth.

These questions require subsequent profiling experiments.

The baseline implementation must remain unchanged during optimization
experiments. Any optimized implementation must be stored separately.

A Transformers warning reported that `torch_dtype` is deprecated in
favor of `dtype`. It did not prevent execution.

## Artifacts

- Implementation: `benchmarks/baseline.py`
- Raw measurements: `experiments/results/e1_baseline.json`
- Execution log: `experiments/logs/e1_baseline.log`
- Report: `docs/E1_REPORT.md`

## Status

E1 completed successfully.
