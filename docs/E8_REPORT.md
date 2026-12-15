# E8 — Batch Size and Sequence Length Scaling

## Objective
Measure how batch size and prompt length affect Qwen3-0.6B
inference latency and throughput on an RTX 2050 4GB.

## Configuration
- Model: Qwen3-0.6B
- Precision: FP16
- GPU: NVIDIA GeForce RTX 2050 4GB
- Batch sizes: 1, 2, 4
- Prompt lengths: 64, 128, 256
- Maximum new tokens: 64
- Warmup iterations: 2 per configuration
- Measured iterations: 5 per configuration
- Generation: greedy, use_cache=True
- Profiling: disabled during benchmark

## Results

| Batch | Prompt | Mean latency (s) | Aggregate tok/s | Per-sequence tok/s |
|---:|---:|---:|---:|---:|
| 1 | 64  | 1.0374 | 61.69  | 61.69 |
| 1 | 128 | 1.1318 | 56.55  | 56.55 |
| 1 | 256 | 1.1142 | 57.44  | 57.44 |
| 2 | 64  | 1.0828 | 118.21 | 59.11 |
| 2 | 128 | 1.1349 | 112.79 | 56.39 |
| 2 | 256 | 1.2395 | 103.27 | 51.63 |
| 4 | 64  | 1.1543 | 221.77 | 55.44 |
| 4 | 128 | 1.2531 | 204.29 | 51.07 |
| 4 | 256 | 1.4517 | 176.35 | 44.09 |

## Observations

1. Increasing batch size substantially improves aggregate throughput.
2. Per-sequence throughput decreases as batch size increases.
3. Longer prompts increase latency, particularly at batch size 4.
4. Batch 4 with prompt length 64 achieved the highest aggregate throughput:
   221.77 tokens/s.
5. All nine configurations completed successfully. No OOM was reported.

## Interpretation

Batching improves total throughput but does not improve individual
request latency. Larger batches and longer prompts increase the
workload and memory pressure.

These measurements demonstrate a throughput/latency trade-off on
this GPU and workload. They do not establish universal scaling behavior.

## Limitations

- Only one GPU and one model were tested.
- Five measured iterations per configuration.
- Results are specific to this generation setup.
- No profiler was active during these measurements.
- E8 changes workload dimensions; it is not itself an implementation
  optimization.
- Do not directly compare these measurements with E4, which used an
  explicit forward loop rather than Hugging Face generate().

## Artifacts

- Script: benchmarks/e8_scaling.py
- Results: experiments/results/e8_scaling.json
- Log: experiments/logs/e8_scaling.log

## Conclusion

E8 establishes the batch-size and prompt-length scaling behavior
needed to choose compatible workloads for E9 optimization comparisons.
