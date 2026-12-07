"""T02: encode English, German, and English–German code-switched queries.

Only TWO Python source files are required: model_loader.py + encode_query.py.

Colab:
    python encode_query.py --model all --output-dir /content/T02_outputs

Optional real queries: UTF-8 CSV with columns query_id,language,query:
    python encode_query.py --model all --input-csv /content/queries.csv

Output: T02_outputs/{jina,colbertv2,colbertx}/*.npy, per-model logs & CSV,
summary_3models.csv, run_summary.json. No training, no document indexing,
no RQ1/RQ2 metric evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from model_loader import CHECKPOINTS, colbertx_process_env

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_QUERIES = [
    {"query_id": "en_001", "language": "en", "query": "what are the symptoms of a heart attack"},
    {"query_id": "de_001", "language": "de", "query": "Was sind die Symptome eines Herzinfarkts?"},
    {"query_id": "cs_001", "language": "cs_en_de", "query": "what are the symptoms of a Herzinfarkt"},
]
MODELS = ("jina", "colbertx", "colbertv2")
FIELDS = [
    "model", "checkpoint", "query_id", "language", "query", "embedding_file",
    "status", "error", "shape", "dtype", "scoring_vectors", "embedding_dim",
    "finite", "zero_vectors", "nonzero_vectors", "norm_min_nonzero",
    "norm_max_nonzero", "norm_max_abs_error", "normalization_check",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_queries(path: Path | None) -> list[dict]:
    if path is None:
        return [q.copy() for q in DEFAULT_QUERIES]
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"query_id", "language", "query"}.issubset(reader.fieldnames):
            raise ValueError("CSV requires columns: query_id,language,query")
        rows = []
        for entry in reader:
            q = {k: (entry.get(k) or "").strip() for k in ("query_id", "language", "query")}
            if any(not value for value in q.values()):
                raise ValueError(f"Empty required cell at CSV row {reader.line_num}")
            rows.append(q)
    if not rows:
        raise ValueError("CSV contains no queries")
    if len({q["query_id"] for q in rows}) != len(rows):
        raise ValueError("CSV query_id values must be unique")
    return rows


def safe_id(value: str) -> str:
    return (re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "query")[:65]


def build_manifest(queries: list[dict]) -> list[dict]:
    return [
        {**q, "embedding_file": f"{i:03d}_{safe_id(q['query_id'])}.npy"}
        for i, q in enumerate(queries)
    ]


def tensor_to_numpy(value: Any):
    """Convert torch tensor to NumPy, preserving scoring values.

    NumPy does not directly support torch.bfloat16; convert BF16 to FP32
    before moving data to CPU. Does not pool or renormalize embeddings.
    """
    tensor = value.detach()
    if str(tensor.dtype) == "torch.bfloat16":
        tensor = tensor.float()
    return tensor.cpu().numpy()


def vector_list(value: Any, expected: int) -> list:
    """Read per-token embeddings. Never pool to a single vector."""
    import numpy as np
    if isinstance(value, (list, tuple)):
        if len(value) == 1 and isinstance(value[0], list) and len(value[0]) == expected:
            value = value[0]
        matrices = list(value)
    else:
        arr = tensor_to_numpy(value) if hasattr(value, "detach") else np.asarray(value)
        if arr.ndim == 3 and arr.shape[0] == expected:
            matrices = list(arr)
        elif arr.ndim == 2 and expected == 1:
            matrices = [arr]
        else:
            raise ValueError(f"Unexpected encoder output shape {arr.shape} for {expected} queries")
    if len(matrices) != expected:
        raise ValueError(f"Expected {expected} query embeddings, got {len(matrices)}")
    result = []
    for value in matrices:
        arr = tensor_to_numpy(value) if hasattr(value, "detach") else np.asarray(value)
        if arr.ndim != 2 or min(arr.shape) < 1:
            raise ValueError(f"Expected nonempty [token, dimension] matrix, got {arr.shape}")
        if not np.issubdtype(arr.dtype, np.floating):
            raise TypeError(f"Embeddings must be floating point; got {arr.dtype}")
        result.append(arr)
    return result


def inspect_embedding(arr, expected_dim: int = 128, tolerance: float = 0.03) -> dict:
    """Check validity and norm of nonzero token vectors; do NOT renormalize them."""
    import numpy as np
    arr = np.asarray(arr)
    if arr.ndim != 2 or min(arr.shape) < 1 or not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"Unexpected scoring matrix {arr.shape} {arr.dtype}")
    finite = bool(np.isfinite(arr).all())
    norms = np.linalg.norm(arr.astype(np.float64), axis=1) if finite else np.empty((0,))
    active = norms > 1e-8
    max_error = float(np.max(np.abs(norms[active] - 1.0))) if active.any() else None
    normalized = bool(finite and active.any() and max_error is not None and max_error <= tolerance)
    return {
        "shape": str(tuple(arr.shape)), "dtype": str(arr.dtype),
        "scoring_vectors": int(arr.shape[0]), "embedding_dim": int(arr.shape[1]),
        "finite": finite, "zero_vectors": int((~active).sum()) if finite else None,
        "nonzero_vectors": int(active.sum()) if finite else None,
        "norm_min_nonzero": float(norms[active].min()) if active.any() else None,
        "norm_max_nonzero": float(norms[active].max()) if active.any() else None,
        "norm_max_abs_error": max_error,
        "normalization_check": "PASS" if normalized else "FAIL",
        "status": "PASS" if finite and arr.shape[1] == expected_dim and normalized else "FAIL",
    }


def run_st_worker(model_name: str, manifest_file: Path, output_dir: Path, device: str, batch_size: int) -> int:
    """ST inference happens in a fresh child process to release GPU memory."""
    import numpy as np
    import torch
    from model_loader import load_model, resolve_device

    output_dir.mkdir(parents=True, exist_ok=True)
    worker_log = {"model": model_name, "checkpoint": CHECKPOINTS[model_name],
                  "backend": "sentence-transformers.MultiVectorEncoder", "python": platform.python_version(),
                  "torch": torch.__version__, "start_utc": utc_now(), "status": "RUNNING"}
    worker_log_path = output_dir / "worker_log.json"
    write_json(worker_log_path, worker_log)
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        actual = resolve_device(device)
        worker_log["device"] = actual
        worker_log["gpu"] = torch.cuda.get_device_name(0) if actual == "cuda" else None
        if actual == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model = load_model(model_name, actual)
        worker_log["load_seconds"] = round(time.perf_counter() - start, 4)
        start = time.perf_counter()
        results = []
        for i in range(0, len(manifest), batch_size):
            batch = manifest[i:i + batch_size]
            with torch.inference_mode():
                encoded = model.encode_query([q["query"] for q in batch], batch_size=len(batch), show_progress_bar=False)
            matrices = vector_list(encoded, len(batch))
            for q, matrix in zip(batch, matrices):
                np.save(output_dir / q["embedding_file"], matrix, allow_pickle=False)
                results.append({"query_id": q["query_id"], "shape": list(matrix.shape),
                                "dtype": str(matrix.dtype), "file": q["embedding_file"]})
                print(f"[{model_name}] {q['query_id']}: {matrix.shape} {matrix.dtype}", flush=True)
        if actual == "cuda":
            torch.cuda.synchronize()
            worker_log["peak_gpu_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 4)
        worker_log["encode_seconds_total"] = round(time.perf_counter() - start, 4)
        worker_log["results"] = results
        worker_log["status"] = "PASS"
    except Exception as exc:
        worker_log["status"] = "FAIL"
        worker_log["error"] = f"{type(exc).__name__}: {exc}"
        worker_log["traceback"] = traceback.format_exc()
        print(worker_log["traceback"], flush=True)
    finally:
        worker_log["end_utc"] = utc_now()
        write_json(worker_log_path, worker_log)
    return 0 if worker_log["status"] == "PASS" else 1


def stream_command(command: list[str], logfile: Path,
                   env: dict[str, str] | None = None) -> int:
    """Mirror subprocess messages to Colab output and an audit file."""
    logfile.parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(command[:4]), "...", flush=True)
    try:
        with logfile.open("w", encoding="utf-8") as f:
            with subprocess.Popen(command, cwd=SCRIPT_DIR, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1,
                                  env=env) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    f.write(line)
                    f.flush()
                    print(line, end="", flush=True)
                return proc.wait()
    except Exception as exc:
        with logfile.open("a", encoding="utf-8") as f:
            f.write(f"\nLAUNCH ERROR: {type(exc).__name__}: {exc}\n")
        print(f"[LAUNCH ERROR] {type(exc).__name__}: {exc}", flush=True)
        return -1


def compile_model_results(model_name: str, manifest: list[dict], output_dir: Path,
                          returncode: int, seconds: float) -> tuple[dict, list[dict]]:
    import numpy as np
    worker_log_file = output_dir / "worker_log.json"
    worker = json.loads(worker_log_file.read_text(encoding="utf-8")) if worker_log_file.exists() else {}
    records: list[dict] = []
    for q in manifest:
        row = {"model": model_name, "checkpoint": CHECKPOINTS[model_name],
               "query_id": q["query_id"], "language": q["language"], "query": q["query"],
               "embedding_file": q["embedding_file"], "error": ""}
        file_path = output_dir / q["embedding_file"]
        if not file_path.exists():
            row.update({"status": "FAIL", "error": "Embedding file missing (worker failed or stopped)"})
        else:
            try:
                row.update(inspect_embedding(np.load(file_path, allow_pickle=False)))
                if row["status"] != "PASS":
                    row["error"] = "Embedding failed finite/dimension/L2 checks"
            except Exception as exc:
                row.update({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"})
        records.append(row)
    write_csv(output_dir / "inference_summary.csv", records)
    success = (returncode == 0 and worker.get("status") == "PASS" and
               len(records) == len(manifest) and all(r["status"] == "PASS" for r in records))
    status = "PASS" if success else "FAIL"
    info = {"model": model_name, "checkpoint": CHECKPOINTS[model_name],
            "status": status, "returncode": returncode, "wall_seconds": round(seconds, 4),
            "query_count": len(manifest), "queries_passed": sum(r["status"] == "PASS" for r in records),
            "worker_status": worker.get("status", "NOT_STARTED"), "backend": worker.get("backend"),
            "python": worker.get("python"), "torch": worker.get("torch"),
            "device": worker.get("device"), "gpu": worker.get("gpu"),
            "load_seconds": worker.get("load_seconds"),
            "encode_seconds_total": worker.get("encode_seconds_total"),
            "peak_gpu_allocated_gib": worker.get("peak_gpu_allocated_gib"),
            "error": worker.get("error") if status == "FAIL" else None,
            "output_directory": str(output_dir), "results": records}
    if status != "PASS" and not info["error"]:
        log_file = output_dir / "stdout_stderr.log"
        tail = log_file.read_text(encoding="utf-8", errors="replace")[-2200:] if log_file.exists() else ""
        info["error"] = tail or "One or more query validation checks failed"
    write_json(output_dir / "inference_log.json", info)
    print(f"[{model_name}] {status}: {info['queries_passed']}/{len(manifest)} queries", flush=True)
    return info, records


def run_all(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    queries = read_queries(args.input_csv.resolve() if args.input_csv else None)
    manifest = build_manifest(queries)
    manifest_file = output_dir / "query_manifest.json"
    write_json(manifest_file, manifest)
    selection = list(MODELS) if args.model == "all" else [args.model]
    # Fail fast instead of spending time downloading checkpoints on CPU when
    # the user explicitly asks for GPU.
    import torch
    cuda_available = bool(torch.cuda.is_available())
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError(
            f"CUDA requested but unavailable (torch={torch.__version__}, "
            f"torch.version.cuda={torch.version.cuda}). "
            "In Colab select Runtime -> Change runtime type -> T4 GPU, then "
            "install CUDA-enabled PyTorch as shown in the provided notebook."
        )
    if args.device == "auto" and not cuda_available:
        print("[T02 WARNING] No CUDA GPU detected; --device auto will use CPU.", flush=True)
    summary = {"purpose": "T02 checkpoint load + query embedding (NOT retrieval evaluation)",
               "start_utc": utc_now(), "models_requested": selection,
               "query_count": len(queries), "models": {}, "status": "RUNNING",
               "main_torch": torch.__version__, "cuda_available": cuda_available,
               "requested_device": args.device}
    all_rows: list[dict] = []
    for model_name in selection:
        print(f"\n{'=' * 14} {model_name.upper()} {'=' * 14}", flush=True)
        subdir = output_dir / model_name
        subdir.mkdir(parents=True, exist_ok=True)
        # Remove outputs from a prior run to avoid false PASS on stale files.
        for stale in subdir.glob("*.npy"):
            stale.unlink()
        for stale_name in ("worker_log.json", "inference_summary.csv", "inference_log.json"):
            stale_file = subdir / stale_name
            if stale_file.exists():
                stale_file.unlink()
        start = time.perf_counter()
        if model_name == "colbertx":
            python_worker = args.colbertx_python.resolve()
            if args.auto_setup_colbertx:
                setup_cmd = [sys.executable, str(SCRIPT_DIR / "model_loader.py"),
                             "--setup-colbertx", "--venv", str(python_worker.parent.parent)]
                setup_rc = stream_command(setup_cmd, subdir / "setup_log.txt")
            else:
                setup_rc = 0 if python_worker.exists() else -1
                if setup_rc:
                    print("Missing ColBERT-X worker. Remove --no-auto-setup-colbertx or create it first.", flush=True)
            if setup_rc == 0:
                cmd = [str(python_worker), str(SCRIPT_DIR / "model_loader.py"),
                       "--colbertx-worker", "--queries-json", str(manifest_file),
                       "--output-dir", str(subdir), "--device", args.device]
                # Also prepend isolated environment in the spawning process;
                # the worker itself rechecks ninja before constructing Checkpoint.
                rc = stream_command(cmd, subdir / "stdout_stderr.log",
                                    env=colbertx_process_env(python_worker))
            else:
                rc = setup_rc
                (subdir / "stdout_stderr.log").write_text("ColBERT-X setup failed. See setup_log.txt\n", encoding="utf-8")
        else:
            cmd = [sys.executable, str(SCRIPT_DIR / "encode_query.py"),
                   "--st-worker", "--model", model_name, "--manifest", str(manifest_file),
                   "--output-dir", str(subdir), "--device", args.device,
                   "--batch-size", str(args.batch_size)]
            rc = stream_command(cmd, subdir / "stdout_stderr.log")
        info, rows = compile_model_results(model_name, manifest, subdir, rc, time.perf_counter() - start)
        summary["models"][model_name] = {k: info[k] for k in (
            "status", "returncode", "wall_seconds", "queries_passed", "error")}
        all_rows.extend(rows)
    write_csv(output_dir / "summary_3models.csv", all_rows)
    summary["status"] = ("PASS" if all(d["status"] == "PASS" for d in summary["models"].values())
                         else "PARTIAL_OR_FAIL")
    summary["end_utc"] = utc_now()
    write_json(output_dir / "run_summary.json", summary)
    print("\n===== FINAL T02 SUMMARY =====", flush=True)
    for name, entry in summary["models"].items():
        print(f"{name:12} {entry['status']:5} ({entry['queries_passed']}/{len(manifest)} queries)", flush=True)
    print("OVERALL:", summary["status"], flush=True)
    print("Outputs:", output_dir, flush=True)
    return 0 if summary["status"] == "PASS" else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="T02 - three ColBERT family query encoders")
    ap.add_argument("--model", choices=["all", *MODELS], default="all")
    ap.add_argument("--input-csv", type=Path, default=None,
                    help="UTF-8 CSV with query_id,language,query (otherwise 3 built-in examples)")
    ap.add_argument("--output-dir", type=Path, default=Path("/content/T02_outputs"))
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--colbertx-python", type=Path, default=Path("/content/t02_plaidx_py311/bin/python"))
    ap.add_argument("--no-auto-setup-colbertx", dest="auto_setup_colbertx", action="store_false")
    ap.add_argument("--st-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--manifest", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be >= 1")
    if args.st_worker:
        if args.model not in {"jina", "colbertv2"} or args.manifest is None:
            ap.error("--st-worker requires --model jina/colbertv2 and --manifest")
        raise SystemExit(run_st_worker(args.model, args.manifest, args.output_dir, args.device, args.batch_size))
    try:
        raise SystemExit(run_all(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[T02 INPUT ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
