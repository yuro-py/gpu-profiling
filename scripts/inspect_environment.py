#!/usr/bin/env python3
"""Read-only inventory of the local GPU inference environment; performs no setup."""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def run(args: list[str]) -> str:
    executable = shutil.which(args[0])
    if executable is None:
        return "not found"
    try:
        result = subprocess.run(
            [executable, *args[1:]], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {exc}"
    output = (result.stdout + result.stderr).strip()
    return output if output else f"exit status {result.returncode}, no output"


def main() -> None:
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"pip: {run([sys.executable, '-m', 'pip', '--version'])}")
    for command, args in (
        ("nvidia-smi", ["nvidia-smi"]),
        ("nvcc", ["nvcc", "--version"]),
        ("nsys", ["nsys", "--version"]),
        ("ncu", ["ncu", "--version"]),
    ):
        print(f"{command}: {run(args)}")

    if importlib.util.find_spec("torch") is None:
        print("PyTorch: not installed")
    else:
        try:
            import torch

            print(f"PyTorch: {torch.__version__}")
            print(f"PyTorch CUDA build: {torch.version.cuda}")
            available = torch.cuda.is_available()
            print(f"PyTorch CUDA available: {available}")
            if available:
                for index in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(index)
                    print(
                        f"CUDA device {index}: {props.name}; "
                        f"{props.total_memory / (1024 ** 3):.2f} GiB"
                    )
        except Exception as exc:  # report inspection failure without changing environment
            print(f"PyTorch inspection error: {type(exc).__name__}: {exc}")

    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")).expanduser()
    model_cache = hf_home / "hub" / "models--Qwen--Qwen3-0.6B"
    snapshots = sorted((model_cache / "snapshots").glob("*")) if model_cache.is_dir() else []
    print(f"HF_HOME: {hf_home} (exists: {hf_home.is_dir()})")
    print(f"Qwen3-0.6B cache entry: {model_cache} (exists: {model_cache.is_dir()})")
    if not snapshots:
        print("Qwen3-0.6B snapshots: none")
    for snapshot in snapshots:
        weights = sorted(snapshot.glob("*.safetensors"))
        resolved_weights = [path for path in weights if path.is_file()]
        print(
            f"Snapshot {snapshot.name}: safetensors={len(weights)}, "
            f"resolved={len(resolved_weights)}"
        )
        for path in weights:
            print(f"  {path.name}: {'resolved file' if path.is_file() else 'missing/dangling'}")


if __name__ == "__main__":
    main()
