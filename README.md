![Banner](./banner.jpg)

# GPU Inference Profiling — Qwen3-0.6B

A hands-on GPU inference performance engineering project using **PyTorch, NVIDIA Nsight Systems, and NVIDIA Nsight Compute**.

The goal is to understand inference performance at the system and kernel level: measure execution, identify bottlenecks, analyze GPU utilization, and evaluate performance trade-offs.

## Hardware & Stack

- **GPU:** NVIDIA RTX 2050 Laptop GPU (4GB)
- **Model:** Qwen3-0.6B
- **Precision:** FP16
- **Framework:** PyTorch
- **Profilers:** NVIDIA Nsight Systems, NVIDIA Nsight Compute
- **Environment:** Linux, CUDA

## Experiments

| ID | Experiment |
|---|---|
| E0 | CUDA environment validation |
| E1 | Baseline inference benchmark |
| E2 | First Nsight Systems timeline |
| E3 | CPU overhead vs GPU execution |
| E4 | Prefill vs decode profiling |
| E5 | First Nsight Compute kernel analysis |
| E6 | Occupancy, SM utilization & memory bandwidth |
| E7 | Bottleneck identification |
| E8 | Batch size & sequence length scaling |
| E9 | SDPA vs eager attention comparison |

## Key Findings

- Decode dominated the measured batch-1 generation workload.
- A selected GEMV kernel showed **97.18% DRAM throughput** in Nsight Compute.
- Batch size 4 achieved **221.77 tokens/s aggregate throughput** at 64 prompt tokens.
- SDPA achieved **60.24 tokens/s**, approximately 9% faster than eager attention in the tested workload.

## Reproducing

```bash
git clone https://github.com/yuro-py/gpu-profiling.git
cd gpu-profiling

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Run individual experiments:

```bash
python -u benchmarks/baseline.py
python -u benchmarks/e8_scaling.py
python -u benchmarks/e9_attention_backend.py
```

See [`docs/`](docs/) for experiment-specific commands, methodology, and findings.

*Built to understand GPU inference performance through measurement, profiling, and experimentation.*
