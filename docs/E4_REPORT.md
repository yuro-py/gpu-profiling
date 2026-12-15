# E4 — Prefill vs Decode Profiling

## Objective

Separate autoregressive inference into its two primary phases:
- Prefill: process the complete prompt and initialize the KV cache.
- Decode: generate subsequent tokens using the existing KV cache.

## Configuration

| Parameter | Value |
|---|---:|
| Model | Qwen3-0.6B |
| GPU | NVIDIA GeForce RTX 2050 |
| Precision | FP16 |
| Prompt tokens | 128 |
| Generated tokens | 64 |
| Decode forward passes | 63 |
| Warmup iterations | 2 |
| Measured iterations | 5 |

The experiment uses an explicit model forward-pass loop. It is not identical
to Hugging Face `generate()` and its total latency should not be directly
compared with E1.

## Measured Results

| Metric | Result |
|---|---:|
| Mean prefill wall time | 0.031363 s |
| Mean prefill CUDA event time | 0.031320 s |
| Mean decode wall time | 1.592888 s |
| Mean decode CUDA event time | 1.592839 s |
| Mean total phase wall time | 1.624251 s |
| Mean decode time per token | 0.025284 s |
| Decode throughput | 39.550812 tokens/s |

Decode accounts for approximately 98.1% of measured total phase time.
Prefill accounts for approximately 1.9%.

## Nsight Systems Capture

Report:
`reports/nsys/e4_prefill_decode.nsys-rep`

SQLite export:
`reports/nsys/e4_prefill_decode.sqlite`

Log:
`experiments/logs/e4_prefill_decode.log`

Results:
`experiments/results/e4_prefill_decode.json`

### NVTX Summary

The capture contains seven instances of each phase: two warmups and five
measured iterations.

| Range | Instances | Total time | Share |
|---|---:|---:|---:|
| E4_DECODE | 7 | 11.273657 s | 96.2% |
| E4_PREFILL | 7 | 0.448321 s | 3.8% |

The aggregate prefill time includes a long outlier, so the five measured
iteration results are the reference for phase latency.

### CUDA API Summary

| CUDA API | Share |
|---|---:|
| cudaLaunchKernel | 51.3% |
| cudaStreamSynchronize | 33.5% |
| cudaMemcpyAsync | 3.2% |
| cudaMalloc | 2.3% |

These percentages describe the aggregated CUDA API summary, not the
percentage of total inference time.

### GPU Kernel Summary

| Kernel | Share |
|---|---:|
| gemv2T_kernel_val (leading variant) | 49.7% |
| internal::gemvx::kernel | 11.2% |
| gemv2T_kernel_val (second variant) | 8.4% |
| CUTLASS FP16 GEMM | 8.3% |

The leading four kernels account for approximately 77.6% of GPU kernel time.
This summary aggregates the captured workload and does not isolate individual
prefill and decode kernels.

## Interpretation

For this workload, decode dominates phase latency because it performs
63 sequential forward passes, while prefill processes the prompt in one
forward pass.

The CUDA API summary shows substantial kernel-launch and synchronization
activity. The kernel summary identifies the dominant kernel families, but
does not yet establish their hardware bottlenecks.

The next experiment will collect a focused Nsight Compute kernel report.

## Caveats

- The explicit forward loop is not identical to Hugging Face `generate()`.
- The `past_key_values` API emitted a deprecation warning but completed.
- Similar wall and CUDA event times do not prove CPU overhead is zero.
- NVTX aggregates include warmups; measured phase latency is reported
  separately.

## E4 Status

Completed successfully.
