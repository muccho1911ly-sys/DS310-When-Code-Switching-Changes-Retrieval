"""T02: model loading + isolated ColBERT-X worker in ONE file.

Public API:
    load_model('jina'|'colbertv2', device='auto')

CLI used by encode_query.py:
    python model_loader.py --setup-colbertx --venv /content/t02_plaidx_py311
    /content/t02_plaidx_py311/bin/python model_loader.py --colbertx-worker ...

ColBERT-X/PLAID-X must run in its own Python 3.11 environment: never import
its dependency stack into the main Colab kernel.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

CHECKPOINTS = {
    "jina": "jinaai/jina-colbert-v2",
    "colbertx": "hltcoe/plaidx-large-clef-mtd-mix-entries-mt5xxl-engeng",
    "colbertv2": "colbert-ir/colbertv2.0",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_device(device: str = "auto") -> str:
    import torch
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Device must be auto/cpu/cuda: {device}")
    actual = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if actual == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU was requested but is not available")
    return actual


def load_model(model_name: str, device: str = "auto"):
    """Load ST-backed models. ColBERT-X is always loaded in its worker process."""
    if model_name not in {"jina", "colbertv2"}:
        raise ValueError("For ColBERT-X use the separate worker (--colbertx-worker)")
    from sentence_transformers import MultiVectorEncoder
    from importlib.metadata import version
    from packaging.version import Version
    if Version(version("sentence-transformers")) < Version("6.0.0"):
        raise RuntimeError("MultiVectorEncoder model loading requires sentence-transformers>=6.0.0")
    model = MultiVectorEncoder(
        CHECKPOINTS[model_name],
        trust_remote_code=(model_name == "jina"),
        device=resolve_device(device),
    )
    model.eval()
    return model


def colbertx_process_env(worker_python: Path) -> dict[str, str]:
    """Make Python 3.11 venv executables (notably ninja) visible to C++ builds.

    Do NOT resolve() the worker Python symlink: it could point outside the venv.
    """
    worker_bin = str(worker_python.parent)
    env = os.environ.copy()
    env["PATH"] = worker_bin + os.pathsep + env.get("PATH", "")
    env.setdefault("MAX_JOBS", "2")  # Limit compilation memory on Colab.
    return env


def verify_ninja_for_colbertx() -> str:
    """Check ninja from inside the active Python 3.11 environment.

    ColBERT-X loads its C++ extension at Checkpoint construction even for CPU.
    """
    venv_bin = str(Path(sys.prefix) / "bin")
    os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("MAX_JOBS", "2")
    path = shutil.which("ninja")
    if not path:
        # Some wheel layouts keep the binary only inside the ninja package.
        try:
            import ninja
            candidate = Path(ninja.__file__).resolve().parent / "data" / "bin" / "ninja"
            if candidate.is_file():
                os.environ["PATH"] = str(candidate.parent) + os.pathsep + os.environ["PATH"]
                path = shutil.which("ninja")
        except ImportError:
            pass
    if not path:
        raise RuntimeError(
            "Ninja CLI not found in ColBERT-X venv. "
            "Install with: <venv>/bin/python -m pip install ninja "
            "or run --setup-colbertx again."
        )
    version = subprocess.run([path, "--version"], capture_output=True, text=True)
    if version.returncode != 0:
        raise RuntimeError(f"Ninja executable failed: {version.stderr}")
    from torch.utils.cpp_extension import is_ninja_available
    if not is_ninja_available():
        raise RuntimeError(f"PyTorch C++ extension loader cannot find ninja at {path}")
    print(f"[ColBERT-X] Ninja OK: {path} (v{version.stdout.strip()})", flush=True)
    return path


def _run_install(cmd: list[str], title: str, env: dict[str, str] | None = None) -> None:
    print(f"[ColBERT-X setup] {title}", flush=True)
    process = subprocess.run(cmd, check=False, env=env)
    if process.returncode:
        raise RuntimeError(f"ColBERT-X installation step failed: {title} (exit {process.returncode})")


def setup_colbertx(venv: Path) -> Path:
    """Install a separate Python 3.11 worker with the T01 PLAID-X dependency pins.

    Requires `uv` in the main Python environment. Download/checkpoint setup
    requires Internet. Reuses existing verified environment on repeated runs.
    """
    venv = venv.resolve()
    worker_python = venv / "bin" / "python"
    ready = venv / "t02_plaidx_ready_v3"
    smoke = (
        "import torch; from colbert.modeling.checkpoint import Checkpoint; "
        "from torch.utils.cpp_extension import is_ninja_available; "
        "assert is_ninja_available(), 'Ninja not on PATH'; "
        "print('ColBERT-X worker verified', torch.__version__)"
    )
    if worker_python.exists():
        verify = subprocess.run(
            [str(worker_python), "-c", smoke],
            check=False, env=colbertx_process_env(worker_python),
        )
        if verify.returncode == 0:
            print(f"[ColBERT-X setup] Reusing {worker_python}", flush=True)
            return worker_python
        print("[ColBERT-X setup] Existing worker incomplete; installing/repairing dependencies", flush=True)

    _run_install([sys.executable, "-m", "uv", "python", "install", "3.11"], "Install Python 3.11")
    if not worker_python.exists():
        _run_install([sys.executable, "-m", "uv", "venv", "--python", "3.11", str(venv)], "Create isolated environment")
    packages = [
        "torch==2.5.1", "torchvision==0.20.1", "torchaudio==2.5.1",
        "transformers==4.44.2", "huggingface-hub==0.25.2",
        "numpy==1.26.4", "datasets==2.21.0", "psutil", "ninja==1.13.2",
        "git+https://github.com/hltcoe/ColBERT-X.git@plaid-x",
    ]
    _run_install(
        [sys.executable, "-m", "uv", "pip", "install", "--python", str(worker_python),
         "--torch-backend=cu121", *packages],
        "Install PLAID-X dependencies (this can download large packages)",
        env=colbertx_process_env(worker_python),
    )
    _run_install(
        [str(worker_python), "-c", smoke],
        "Verify PLAID-X import and PyTorch ninja availability",
        env=colbertx_process_env(worker_python),
    )
    ready.write_text("ready", encoding="utf-8")
    print(f"[ColBERT-X setup] READY: {worker_python}", flush=True)
    return worker_python


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def colbertx_worker(queries_json: Path, output_dir: Path, device: str) -> int:
    """Run ColBERT-X checkpoint + export one float embedding matrix per query."""
    import numpy as np
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    worker_log_path = output_dir / "worker_log.json"
    log = {
        "model": "colbertx", "checkpoint": CHECKPOINTS["colbertx"],
        "backend": "PLAID-X Checkpoint.queryFromText", "python": platform.python_version(),
        "torch": torch.__version__, "start_utc": utc_now(), "status": "RUNNING",
    }
    _write_json(worker_log_path, log)
    try:
        # Must run *inside* the PLAID-X Python process before Checkpoint(...).
        # PyTorch's extension builder looks up 'ninja' on PATH.
        log["ninja_executable"] = verify_ninja_for_colbertx()
        from colbert.infra import ColBERTConfig
        from colbert.modeling.checkpoint import Checkpoint
        queries = json.loads(queries_json.read_text(encoding="utf-8"))
        actual_device = resolve_device(device)
        log["device"] = actual_device
        log["gpu"] = torch.cuda.get_device_name(0) if actual_device == "cuda" else None
        if actual_device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model = Checkpoint(CHECKPOINTS["colbertx"], colbert_config=ColBERTConfig()).to(actual_device).eval()
        log["load_seconds"] = round(time.perf_counter() - start, 4)
        log["query_maxlen"] = int(model.colbert_config.query_maxlen)
        start = time.perf_counter()
        results = []
        for q in queries:
            # Avoid batching pitfalls in different PLAID-X versions.
            with torch.inference_mode():
                encoded = model.queryFromText([q["query"]], bsize=1, to_cpu=True)
            if isinstance(encoded, (list, tuple)):
                if len(encoded) != 1:
                    raise ValueError(f"Expected 1 query output, got {len(encoded)}")
                encoded = encoded[0]
            if hasattr(encoded, "detach"):
                encoded = encoded.detach().cpu().numpy()
            arr = np.asarray(encoded)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.floating):
                raise ValueError(f"Invalid ColBERT-X query embedding shape/dtype: {arr.shape}, {arr.dtype}")
            file_name = q["embedding_file"]
            if Path(file_name).name != file_name or not file_name.endswith(".npy"):
                raise ValueError("Unsafe embedding filename")
            np.save(output_dir / file_name, arr, allow_pickle=False)
            results.append({"query_id": q["query_id"], "shape": list(arr.shape), "dtype": str(arr.dtype), "file": file_name})
            print(f"[colbertx] {q['query_id']}: {arr.shape} {arr.dtype}", flush=True)
        if actual_device == "cuda":
            torch.cuda.synchronize()
            log["peak_gpu_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 4)
        log["encode_seconds_total"] = round(time.perf_counter() - start, 4)
        log["results"] = results
        log["status"] = "PASS"
    except Exception as exc:
        log["status"] = "FAIL"
        log["error"] = f"{type(exc).__name__}: {exc}"
        log["traceback"] = traceback.format_exc()
        print(log["traceback"], flush=True)
    finally:
        log["end_utc"] = utc_now()
        _write_json(worker_log_path, log)
    return 0 if log["status"] == "PASS" else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="T02 model loading + ColBERT-X worker")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--setup-colbertx", action="store_true")
    group.add_argument("--colbertx-worker", action="store_true")
    ap.add_argument("--venv", type=Path, default=Path("/content/t02_plaidx_py311"))
    ap.add_argument("--queries-json", type=Path)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = ap.parse_args()
    if args.setup_colbertx:
        try:
            setup_colbertx(args.venv)
        except Exception as exc:
            print(f"[SETUP FAIL] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            raise SystemExit(1)
    else:
        if args.queries_json is None or args.output_dir is None:
            ap.error("--colbertx-worker requires --queries-json and --output-dir")
        raise SystemExit(colbertx_worker(args.queries_json, args.output_dir, args.device))


if __name__ == "__main__":
    main()
