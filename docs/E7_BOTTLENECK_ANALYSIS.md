# E7 — Bottleneck Analysis

## Objective

Synthesize E1–E6 measurements to identify the dominant workload,
runtime, and GPU kernel characteristics before changing the workload
in E8.

## Environment

- Model: Qwen3-0.6B
- GPU: NVIDIA GeForce RTX 2050
- Precision: FP16
- Batch size: 1
- E1 prompt: 128 tokens
- E1 generation: 64 tokens

## 1. E1 Baseline

| Metric | Result |
|---|---:|
| Mean generation latency | 1.068302 s |
| Median generation latency | 1.061562 s |
| Standard deviation | 0.021252 s |
| Mean throughput | 59.908 tokens/s |
| Peak allocated GPU memory | 1167.37 MiB |
| Peak reserved GPU memory | 1186.00 MiB |

This is the unprofiled Hugging Face generate() baseline.

## 2. E4 Prefill Versus Decode

| Phase | Mean wall time |
|---|---:|
| Prefill | 0.031363 s |
| Decode | 1.592888 s |
| Total phase time | 1.624251 s |

Approximate phase shares:

- Prefill: 1.93%
- Decode: 98.07%

The explicit E4 implementation performs one prefill forward pass,
then 63 sequential decode forward passes using the KV cache.

E4 is not identical to E1's Hugging Face generate() implementation.
Their absolute latency values must not be compared directly.

## 3. E3 CUDA API Summary

| CUDA API | Calls | Aggregate time | Share |
|---|---:|---:|---:|
| cudaLaunchKernel | 713973 | 1.859473 s | 54.0% |
| cudaStreamSynchronize | 810 | 1.143669 s | 33.2% |
| cudaMemcpyAsync | 4401 | 0.128487 s | 3.7% |
| cuLibraryLoadData | 36 | 0.154113 s | 4.5% |

These are aggregated CUDA API durations. They are not a direct
measurement of CPU-only time or end-to-end latency shares.

## 4. E4 CUDA API Summary

| CUDA API | Calls | Aggregate time | Share |
|---|---:|---:|---:|
| cudaLaunchKernel | 702646 | 1.842343 s | 51.3% |
| cudaStreamSynchronize | 1202 | 1.203097 s | 33.5% |
| cudaMemcpyAsync | 1202 | 0.114343 s | 3.2% |
| cudaMalloc | 769 | 0.083873 s | 2.3% |

The summaries show substantial launch and synchronization activity.
They do not prove that CPU overhead is the dominant bottleneck.

## 5. E4 GPU Kernel Summary

| Kernel family | Share |
|---|---:|
| gemv2T_kernel_val, leading variant | 49.7% |
| internal::gemvx::kernel | 11.2% |
| gemv2T_kernel_val, second variant | 8.4% |
| CUTLASS FP16 GEMM | 8.3% |

The leading four entries account for approximately 77.6% of aggregate
GPU kernel time.

## 6. E6 Targeted NCU Findings

Selected kernel family: gemv2T_kernel_val

| Metric | Value |
|---|---:|
| Kernel duration | 2.87 ms |
| Memory throughput | 108.64 GB/s |
| DRAM throughput | 97.18% |
| SM compute throughput | 39.37% |
| L1/TEX throughput | 39.44% |
| L2 throughput | 58.24% |
| Achieved occupancy | 66.18% |
| Theoretical occupancy | 66.67% |

The selected launch is strongly DRAM-throughput constrained.
Achieved occupancy is close to theoretical occupancy for this launch.

This is a single selected launch, not a whole-model measurement.

## 7. Bottleneck Assessment

### Strong evidence

1. Decode dominates E4 phase latency at approximately 98.1%.
2. The selected gemv2T kernel launch is close to the measured DRAM
   throughput ceiling.
3. The leading GEMV kernel family accounts for a large share of aggregate
   GPU kernel time.

### Investigate further

1. CUDA launch and synchronization activity is substantial.
2. The effect of batch size on aggregate throughput and per-request latency
   has not yet been measured.
3. The effect of prompt length on prefill and decode has not yet been
   measured systematically.

### Not established

1. The entire model is not proven to be memory-bound.
2. The selected E6 launch is not proven to be a decode-only launch.
3. CUDA API summary percentages are not CPU-overhead percentages.
4. E1 and E4 absolute latency values are not directly comparable.

## 8. E8 Hypotheses

E8 will vary batch size and prompt length while holding model, precision,
generation length, and decoding strategy constant.

Questions:

- Does aggregate throughput improve with batch size?
- How does per-sequence latency change?
- How does prompt length affect generation latency?
- How does peak allocated GPU memory scale?
- Does the 4 GB GPU impose a practical batch/sequence limit?

No optimization is implemented in E7.

## Artifacts

- E1 results: experiments/results/e1_baseline.json
- E4 results: experiments/results/e4_prefill_decode.json
- E3 NSys summary: reports/nsys/e7_e3_summary.txt
- E4 NSys summary: reports/nsys/e7_e4_summary.txt
- E3 capture: reports/nsys/e3_cpu_gpu.nsys-rep
- E4 capture: reports/nsys/e4_prefill_decode.nsys-rep
- E6 NCU report: reports/ncu/e6_gemv2t.ncu-repz
- E6 NCU details: reports/ncu/e6_gemv2t_details.txt

## E7 Status

Completed successfully.
