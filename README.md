# gpu-profiling

E0 establishes the reproducible project layout and documents local environment inspection for the planned PyTorch inference lab. No model inference or experiment implementation is included in E0.

Start with [docs/E0.md](docs/E0.md). Run the read-only inspector with:

```bash
python3 scripts/inspect_environment.py
```

The target environment is an Ubuntu Linux host with an NVIDIA RTX 2050 4GB, PyTorch, Qwen3-0.6B, Nsight Systems, and Nsight Compute. Hardware validation must be run on that host; reports from another machine are not substitutes.
