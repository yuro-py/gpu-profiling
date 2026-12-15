# E2 — First Nsight Systems Timeline

## Objective
Capture Qwen3-0.6B CUDA execution using Nsight Systems CLI.

## Configuration
- GPU: NVIDIA RTX 2050 4GB
- Model: Qwen3-0.6B
- Dtype: FP16
- Batch size: 1
- Prompt: 128 tokens
- Generated tokens: 64
- Profiling: Nsight Systems
- Traces: CUDA, OS runtime
- Execution: Normal user, offline model cache

## Capture validation
- Generation completed successfully.
- Exactly 64 tokens generated.
- NSys report successfully generated.
- SQLite export successfully generated.

## Artifacts
- reports/nsys/e2_qwen3_timeline.nsys-rep
- reports/nsys/e2_qwen3_timeline.sqlite

## CUDA API observations

| API | Total time (ns) | Share |
|---|---:|---:|
| cudaLaunchKernel | 322826467 | 40.6% |
| cudaStreamSynchronize | 172681240 | 21.7% |
| cuLibraryLoadData | 162978620 | 20.5% |
| cudaMemcpyAsync | 107743647 | 13.5% |
| cudaMalloc | 5537746 | 0.7% |

101,997 cudaLaunchKernel calls were recorded.

These are aggregate CUDA API durations, not total inference wall-clock percentages.

## GPU kernel observations

| Kernel | Time share |
|---|---:|
| gemv2T_kernel_val | 49.6% |
| internal::gemvx::kernel | 11.1% |
| gemv2T_kernel_val variant | 8.4% |
| CUTLASS FP16 GEMM | 8.2% |

The first four account for approximately 77.3% of reported GPU kernel time.

## Interpretation

Matrix-vector and matrix multiplication kernels are prominent.

The report includes initialization and model-loading activity. Consequently,
the API summary cannot yet be treated as a steady-state generation breakdown.

Kernel names and aggregate durations do not prove memory-bound,
compute-bound or launch-bound behavior.

E3 will isolate repeated generation and examine CPU/GPU execution.

## Status
E2 completed successfully.
