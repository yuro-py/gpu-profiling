# E5 — First Nsight Compute Kernel Report

## Objective

Capture and inspect an individual GPU kernel using NVIDIA Nsight Compute
(NCU), introducing kernel-level metrics and launch analysis.

## Configuration

| Parameter | Value |
|---|---|
| Model | Qwen3-0.6B |
| GPU | NVIDIA GeForce RTX 2050 |
| Compute capability | 8.6 |
| Precision | FP16 |
| Prompt tokens | 128 |
| Requested generated tokens | 64 |
| Warmup iterations | 2 |
| NCU launch count | 1 |
| NCU metric set | basic |

## Execution Result

The workload completed successfully and generated 64 tokens.

Generation wall time under NCU profiling: 5.258753 seconds.

This is a profiled execution and must not be compared directly with
unprofiled E1 latency. NCU replays kernels and collects hardware metrics,
which adds substantial overhead.

## Captured Kernel

NCU captured:

`vectorized_elementwise_kernel<4, FillFunctor<bool>, ...>`

This is a small boolean-fill utility kernel, not a representative
matrix/vector computation from the model.

## Kernel Metrics

| Metric | Value |
|---|---:|
| Duration | 1.86 us |
| Grid size | 1 block |
| Block size | 128 threads |
| Threads | 128 |
| GPU SM count | 16 |
| Registers per thread | 16 |
| Theoretical occupancy | 100% |
| Achieved occupancy | 8.26% |
| Achieved active warps per SM | 3.97 |
| DRAM throughput | 2.88% |
| L1/TEX cache throughput | 15.70% |
| L2 cache throughput | 2.07% |
| SM compute throughput | 0.11% |

## Interpretation

The selected kernel launches only one block on a GPU with 16 SMs.
Consequently, it cannot distribute work across the full GPU.

The low achieved occupancy and throughput describe this particular tiny
kernel launch. They do not describe overall Qwen3 inference utilization.

NCU's estimated speedup warning is specific to this launch configuration.
It must not be interpreted as a potential end-to-end model speedup.

## Kernel Selection Limitation

The capture used:

- NVTX range filter: `E5_NCU_GENERATION`
- `--launch-count 1`

This selected the first matching kernel launch, not the most time-consuming
or computationally representative kernel.

Earlier NSys experiments identified `gemv2T_kernel_val` as the leading
kernel family by aggregate GPU kernel time. E6 will explicitly filter for
that kernel family to obtain more meaningful hardware metrics.

## Artifacts

- Capture script: `benchmarks/e5_ncu_capture.py`
- NCU report: `reports/ncu/e5_first_kernel.ncu-repz`
- NCU text export: `reports/ncu/e5_first_kernel_details.txt`

## Caveats

- NCU profiling changes execution time due to metric collection and replay.
- One kernel launch cannot characterize the full inference workload.
- Occupancy and throughput values must be interpreted with grid size,
  duration, and kernel purpose.
- This experiment is an introduction to NCU, not a model bottleneck study.

## E5 Status

Completed successfully.
