# E6 — Occupancy, SM Utilization, and Memory Bandwidth

## Objective

Profile a representative GPU kernel identified by earlier Nsight Systems
captures and inspect its compute throughput, DRAM throughput, memory
workload, and occupancy.

## Configuration

| Parameter | Value |
|---|---|
| Model | Qwen3-0.6B |
| GPU | NVIDIA GeForce RTX 2050 |
| Compute capability | 8.6 |
| Precision | FP16 |
| Prompt tokens | 128 |
| Generated tokens | 64 |
| Warmup iterations | 2 |
| NCU kernel filter | gemv2T_kernel_val |
| NCU launch count | 1 |

## Execution

The generation workload completed successfully and generated 64 tokens.

Generation wall time under NCU profiling: 4.497623 seconds.

This profiled duration is not comparable to unprofiled baseline latency.

## Captured Kernel

`gemv2T_kernel_val`

Launch configuration:

| Metric | Value |
|---|---:|
| Grid size | 18,992 blocks |
| Block size | 128 threads |
| Kernel duration | 2.87 ms |

## GPU Speed Of Light Throughput

| Metric | Value |
|---|---:|
| DRAM throughput | 97.18% |
| Memory throughput | 97.18% |
| SM compute throughput | 39.37% |
| L1/TEX cache throughput | 39.44% |
| L2 cache throughput | 58.24% |
| DRAM frequency | 6.99 GHz |
| SM frequency | 1.45 GHz |
| Elapsed cycles | 4,177,537 |

The selected kernel launch operates close to the reported DRAM bandwidth
ceiling, while SM compute throughput is substantially lower. This is
strong evidence of a memory-bandwidth-constrained kernel launch.

## Memory Workload Analysis

| Metric | Value |
|---|---:|
| Memory throughput | 108.64 GB/s |
| Maximum bandwidth utilization | 97.18% |
| Memory busy | 58.24% |
| L1/TEX hit rate | 10.21% |
| L2 hit rate | 1.86% |
| Memory pipe busy | 39.37% |
| Local memory spilling requests | 0 |
| Shared memory spilling requests | 0 |

The low reported cache hit rates and high DRAM throughput are consistent
with substantial traffic reaching device memory. These metrics should be
interpreted together rather than in isolation.

## Occupancy

| Metric | Value |
|---|---:|
| Theoretical occupancy | 66.67% |
| Achieved occupancy | 66.18% |
| Theoretical active warps per SM | 32 |
| Achieved active warps per SM | 31.77 |
| Register block limit per SM | 8 |

Achieved occupancy is close to theoretical occupancy. Register usage is
the limiting factor in the reported theoretical occupancy.

NCU's estimated local speedup warning is not a guaranteed runtime
improvement and does not imply an equivalent end-to-end speedup.

## Interpretation

The selected `gemv2T_kernel_val` launch is strongly DRAM-throughput
constrained according to the reported NCU metrics.

The occupancy result does not indicate a large gap between achievable
and achieved occupancy. Increasing occupancy is therefore not an obvious
first optimization target for this launch.

Earlier E4 results showed that decode dominates the measured phase time.
Earlier NSys kernel summaries identified this kernel family as the largest
contributor to aggregate GPU kernel time.

Together, these results motivate the hypothesis that batch-1 decode is
strongly influenced by memory-intensive matrix/vector operations.

## Limitations

- NCU captured one matching kernel launch, not every launch in generation.
- The capture did not independently distinguish prefill from decode.
- Kernel-level bandwidth utilization must not be interpreted as whole-model
  bandwidth utilization.
- NCU profiling adds overhead; profiled generation time is not a baseline.
- High DRAM throughput is evidence of bandwidth pressure, but this single
  launch does not establish the bottleneck for every workload configuration.

## Artifacts

- Workload script: `benchmarks/e5_ncu_capture.py`
- NCU report: `reports/ncu/e6_gemv2t.ncu-repz`
- NCU details: `reports/ncu/e6_gemv2t_details.txt`

## E6 Status

Completed successfully.
