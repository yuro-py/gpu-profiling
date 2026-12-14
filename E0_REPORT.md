# E0 completion report

## Scope and outcome

E0 lays down a minimal, reproducible repository layout, a read-only environment inspector, ignore rules, and setup/validation documentation. No model was downloaded, no package installed, no CUDA/driver setting changed, and no inference or experiment was run. There is no E1 implementation.

## Repository inspected

- Local clone: `/home/rdx/Projects/profiling`
- Remote: `git@github.com:yuro-py/gpu-profiling.git`
- Branch: `main`, tracking `origin/main`
- Starting commit: `2b190407ac84ccc9bd4ab1c00eabaf8348a97142` (`first commit`)
- Starting Git state: clean; `main` was equal to its recorded `origin/main` tracking ref.
- Existing tracked content: only `README.md`, containing `# gpu-profiling`.
- A live `git ls-remote origin HEAD` check could not resolve `github.com` in this execution environment. Thus live remote state and push reachability are not confirmed here.

## Created

- `.gitignore` for Python/environment artifacts, model weights/caches, experiment outputs, profiler reports, temp output, and editor/OS files.
- `README.md` describing E0 and linking to its setup guide.
- `docs/E0.md` with target requirements, validation, profiler privilege/ownership guidance, and a future experiment record schema.
- `scripts/inspect_environment.py`, a standard-library-only, read-only environment inventory script.
- Reserved directories for source, benchmarks, configuration, logs, results, NSys, NCU, and temporary profiler output. Placeholder `.gitkeep` files preserve otherwise-empty output directories.

## Directory structure

```text
.gitignore
README.md
E0_REPORT.md
docs/E0.md
scripts/inspect_environment.py
src/
benchmarks/
config/
experiments/
  logs/.gitkeep
  results/.gitkeep
reports/
  nsys/.gitkeep
  ncu/.gitkeep
tmp/
  profiler/.gitkeep
```

The source, benchmark, and config directories are deliberately empty in E0. `reports/nsys/` and `reports/ncu/` are separate.

## What was inspected and actually validated here

These are observations about the current Codex execution environment, not claims about the user's RTX 2050 host:

- Python: 3.12.16.
- pip: 26.3.
- `nvidia-smi`: present but failed to communicate with the NVIDIA driver; no GPU model or driver was established.
- CUDA compiler: `nvcc` at `/opt/cuda/bin/nvcc`, CUDA toolkit 13.5.37.
- Nsight Systems: `/usr/bin/nsys`, version 2026.5.2.323-265239015215v0.
- Nsight Compute: `/usr/bin/ncu`, version 2026.4.0.0.
- `/proc/driver/nvidia/params` reports `RmProfilingAdminOnly: 1` in this environment. This supports using privileged NCU here but does not validate the user's local driver policy or prove a profiler capture works.
- PyTorch and Transformers are not installed here; PyTorch CUDA availability/device properties could not be checked.
- A Hugging Face cache entry and snapshot metadata for `Qwen/Qwen3-0.6B` exist here. Its `model.safetensors` link resolves to a 1,503,300,328-byte weight file. Cache presence was inspected; loading the model was deliberately not attempted.
- Disk at `/home`: 475G total, 196G available. RAM: 15GiB total, 7.5GiB available at inspection time.
- Repository was clean at inspection. A live remote lookup failed with DNS resolution error (`Could not resolve hostname github.com`); remote connectivity is not validated.

No GPU inference, profiler workload, package installation, model download, or test suite was run.

## Outstanding local validation

Run the following on the Ubuntu machine that has the RTX 2050. The environment in which this report was prepared has no usable NVIDIA driver, so its observations cannot stand in for the local machine. In particular, record the actual GPU/driver, PyTorch CUDA build and availability, device properties, cache completeness, profiler access, and disk/RAM there.

From the repository root, the first copy-pastable command is:

```bash
python3 scripts/inspect_environment.py
```

For a complete local transcript of versions, model cache, profiler permission state, storage, and memory, paste this block in the local terminal:

```bash
python3 --version
python3 -m pip --version
nvidia-smi
command -v nvcc && nvcc --version || echo 'nvcc not installed'
python3 - <<'PY'
import torch
print('PyTorch:', torch.__version__)
print('PyTorch CUDA build:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'device {i}: {p.name}; {p.total_memory / 1024**3:.2f} GiB')
PY
printf 'HF_HOME=%s\n' "${HF_HOME:-$HOME/.cache/huggingface}"
ls -la "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--Qwen--Qwen3-0.6B/snapshots" 2>&1
test -f "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--Qwen--Qwen3-0.6B/snapshots/$(cat "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--Qwen--Qwen3-0.6B/refs/main")/model.safetensors" && echo 'model weight link resolves' || echo 'model weight link missing'
command -v nsys && nsys --version
command -v ncu && ncu --version
id
sudo awk '/RmProfilingAdminOnly/ {print}' /proc/driver/nvidia/params
sudo env HOME="$HOME" PATH="$PATH" HF_HOME="$HOME/.cache/huggingface" /usr/bin/ncu --version
df -h .
free -h
```

The PyTorch snippet should be run only if PyTorch is already installed; it imports but does not load a model or run inference. If it is not installed, record that fact; E0 does not install it. The command block checks that the selected snapshot's `model.safetensors` link resolves without downloading anything. A resolved weight path confirms a cached file exists, not that PyTorch can load it.

For actual NCU counter access, the prescribed future invocation prefix is exactly:

```bash
sudo env HOME="$HOME" PATH="$PATH" HF_HOME="$HOME/.cache/huggingface" /usr/bin/ncu ...
```

Do not run a profiling workload as part of E0. NCU's `--version` command checks the binary and privilege-preserving launch only; true counter access requires a CUDA workload and is left for a later authorized experiment. NVIDIA documents Linux counter profiling as requiring root/`sudo` or an explicitly enabled non-admin policy in applicable configurations ([NVIDIA counter permission guidance](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm)). Nsight Systems should normally run as the same non-root user as the target application ([Nsight Systems installation guide](https://docs.nvidia.com/nsight-systems/InstallationGuide/)).

## Risks and limitations

- Hardware details are not inferred from this execution environment.
- PyTorch/CUDA compatibility and full model cache presence remain unverified on the target machine.
- Profiler version output does not guarantee driver/tool compatibility, trace permissions, or counter access.
- Root-run NCU may leave root-owned files; keep NCU artifacts in `reports/ncu/` and manage ownership per individual report. Use `reports/nsys/` for normal-user NSys output.
- Push status: both E0 commits were pushed to `origin/main`; final commit is `906fbd6f38b5896c1e8c4d89f71cd7b322fc87dd`. The working tree is clean. The existing repository history was preserved.
