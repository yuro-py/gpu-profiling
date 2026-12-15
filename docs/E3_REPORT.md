# E3 — CPU Overhead vs GPU Execution

## Objective

Investigate CPU-side CUDA API activity, GPU kernel execution,
synchronization, and the relationship between host wall time and
CUDA event elapsed time.

## Environment

- GPU: NVIDIA RTX 2050 4GB
- PyTorch: 2.15.0+cu132
- CUDA runtime: 13.2
- Transformers: 5.27.1
- Model: Qwen3-0.6B
- Dtype: FP16

## Configuration

| Parameter | Value |
|---|---:|
| Batch size | 1 |
| Prompt tokens | 128 |
| Generated tokens | 64 |
| Warmup iterations | 2 |
| Measured iterations | 5 |
| Profiler | Nsight Systems |
| Traces | CUDA, NVTX, OS runtime |

## Measurements

| Iteration | Wall time (s) | CUDA event time (s) |
|---:|---:|---:|
| 1 | 1.3749 | 1.3749 |
| 2 | 1.3616 | 1.3616 |
| 3 | 1.3718 | 1.3717 |
| 4 | 1.4491 | 1.4491 |
| 5 | 1.7225 | 1.7225 |

| Aggregate metric | Result |
|---|---:|
| Mean wall time | 1.4560 s |
| Mean CUDA event time | 1.4559 s |
| Mean diagnostic residual | Approximately 0.0000 s |

## CUDA API observations

| API | Total time (ns) | Share |
|---|---:|---:|
| cudaLaunchKernel | 1859472928 | 54.0% |
| cudaStreamSynchronize | 1143668911 | 33.2% |
| cuLibraryLoadData | 154113107 | 4.5% |
| cudaMemcpyAsync | 128487350 | 3.7% |

The capture recorded 713,973 cudaLaunchKernel calls.

These are aggregate API durations and must not be interpreted as
percentages of total inference wall-clock time.

## NVTX observations

Five generation ranges were recorded:

| Range | Duration |
|---|---:|
| Iteration 1 | 1.3748 s |
| Iteration 2 | 1.3615 s |
| Iteration 3 | 1.3717 s |
| Iteration 4 | 1.4490 s |
| Iteration 5 | 1.7224 s |

## Interpretation

Wall-clock time and CUDA event time were nearly identical.

This does not prove CPU overhead is zero. CUDA events measure elapsed
time on the GPU stream, and host-side work or synchronization can
interact with asynchronous execution.

The difference between wall time and event time is therefore not a
direct CPU overhead measurement.

The fifth iteration was noticeably slower than the first four.

The high CUDA launch and stream synchronization API durations warrant
further timeline investigation.

## Limitations

This experiment does not establish:
- Pure CPU execution time.
- Exact GPU idle time.
- Whether the workload is CPU-bound or GPU-bound.
- Memory bandwidth utilization.
- Kernel occupancy or compute utilization.

The CUDA API summary aggregates initialization and measured workload
activity. NVTX ranges provide a more useful boundary for later analysis.

## Artifacts

- Implementation: benchmarks/e3_cpu_gpu.py
- Results: experiments/results/e3_cpu_gpu.json
- Log: experiments/logs/e3_cpu_gpu.log
- NSys report: reports/nsys/e3_cpu_gpu.nsys-rep
- SQLite export: reports/nsys/e3_cpu_gpu.sqlite

## Status

E3 completed successfully.
