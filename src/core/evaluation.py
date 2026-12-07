"""evaluation.py (TR02) — metric truy hồi: nDCG@k, RR@k, MRR, hạng của tài liệu liên quan.

Quy ước (khớp experiment_schema.md):
  * Hạng dùng đúng cột `rank` của run (bắt đầu từ 1). Không sắp xếp lại theo score.
  * Không tìm thấy tài liệu liên quan trong run -> first_rel_rank = NaN, status = "not_in_topk", RR = 0, nDCG = 0.
    KHÔNG gán hạng 0.
  * nDCG: gain tuyến tính (gain = relevance), discount 1/log2(rank+1); IDCG tính trên TOÀN BỘ qrels của truy vấn,
    cắt ở k. Với relevance nhị phân (0/1) trùng với gain 2^rel-1.
  * RR@k: 1/hạng của tài liệu liên quan đầu tiên nếu hạng <= k, ngược lại 0. MRR = trung bình RR trên các truy vấn.
  * Δ: delta = sau - trước. delta_rank > 0 nghĩa là hạng XẤU đi; delta_ndcg10 > 0 là cải thiện.
"""
from __future__ import annotations
import argparse
import math
import re
from typing import Callable, Dict, Optional

import pandas as pd

Qrels = Dict[str, Dict[str, int]]   # qrel_key -> {pid: relevance}


# ----------------------------------------------------------------------------- metric thuần
def dcg(gains_by_rank: Dict[int, float], k: int) -> float:
    """gains_by_rank: {rank(>=1): gain}. Chỉ tính rank <= k."""
    return sum(g / math.log2(r + 1) for r, g in gains_by_rank.items() if r <= k)


def ndcg_at_k(ranked: Dict[int, str], rels: Dict[str, int], k: int = 10) -> float:
    """ranked: {rank: doc_id} của run; rels: {doc_id: relevance} của TOÀN BỘ qrels."""
    gains = {r: rels.get(d, 0) for r, d in ranked.items() if rels.get(d, 0) > 0}
    ideal = sorted((g for g in rels.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return 0.0 if idcg == 0 else dcg(gains, k) / idcg


def first_relevant_rank(ranked: Dict[int, str], rels: Dict[str, int]) -> Optional[int]:
    hits = [r for r, d in ranked.items() if rels.get(d, 0) > 0]
    return min(hits) if hits else None


def rr_at_k(first_rank: Optional[int], k: int = 10) -> float:
    return 1.0 / first_rank if (first_rank is not None and first_rank <= k) else 0.0


def mrr(rr_values) -> float:
    rr_values = list(rr_values)
    return sum(rr_values) / len(rr_values) if rr_values else float("nan")


# ----------------------------------------------------------------------------- qrels
def qrel_key_from_query_id(query_id: str) -> str:
    """'524332' | 's524332-en' | 's524332-en-de-01-cs' -> '524332' (qid mMARCO)."""
    m = re.match(r"^s?(\d+)", str(query_id))
    if not m:
        raise ValueError(f"Không suy được qid từ query_id={query_id!r}")
    return m.group(1)


def load_qrels(path: str) -> Qrels:
    """Đọc qrels từ 1 trong 3 định dạng:
       - pilot_candidates.tsv (có cột positive_pids, phân tách dấu phẩy; mọi relevance = 1)
       - qrels.csv của schema TR03 (seed_id, pid, relevance)
       - qrels.dev.small.tsv gốc MS MARCO (4 cột: qid 0 pid rel, không header)
    Khóa trả về là qid dạng chuỗi số (bỏ tiền tố 's')."""
    sep = "\t" if path.endswith((".tsv", ".txt")) else ","
    head = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, nrows=1)
    out: Qrels = {}
    if "positive_pids" in head.columns:
        df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
        for qid, pids in zip(df["qid"], df["positive_pids"]):
            out[qid.strip()] = {p.strip(): 1 for p in pids.split(",") if p.strip()}
    elif {"seed_id", "pid"} <= set(head.columns):
        df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
        if "pid_status" in df.columns:   # chỉ lấy tập chính nếu có cờ
            df = df[df["pid_status"].isin(["main", ""])]
        for seed, pid, rel in zip(df["seed_id"], df["pid"], df.get("relevance", ["1"] * len(df))):
            out.setdefault(qrel_key_from_query_id(seed), {})[pid.strip()] = int(rel)
    else:
        df = pd.read_csv(path, sep=sep, header=None, dtype=str, keep_default_na=False)
        if df.shape[1] != 4:
            raise ValueError("Không nhận dạng được định dạng qrels")
        for qid, _, pid, rel in df.itertuples(index=False):
            out.setdefault(qid.strip(), {})[pid.strip()] = int(rel)
    return out


# ----------------------------------------------------------------------------- đánh giá run
def evaluate_run(run: pd.DataFrame, qrels: Qrels, ndcg_k: int = 10, rr_k: int = 10,
                 key_fn: Callable[[str], str] = qrel_key_from_query_id,
                 on_missing_qrels: str = "raise") -> pd.DataFrame:
    """run: cột query_id, doc_id, rank, score (+ run_id tùy chọn). Trả về 1 dòng / (run_id, query_id)."""
    need = {"query_id", "doc_id", "rank"}
    if not need <= set(run.columns):
        raise ValueError(f"run thiếu cột {need - set(run.columns)}")
    run = run.copy()
    run["query_id"] = run["query_id"].astype(str)
    run["doc_id"] = run["doc_id"].astype(str)
    run["rank"] = run["rank"].astype(int)
    if (run["rank"] < 1).any():
        raise ValueError("rank phải >= 1 (không dùng hạng 0)")
    if "run_id" not in run.columns:
        run["run_id"] = ""
    rows = []
    for (run_id, qid), g in run.groupby(["run_id", "query_id"], sort=False):
        if g["rank"].duplicated().any():
            raise ValueError(f"rank trùng trong run_id={run_id!r}, query_id={qid!r}")
        if g["doc_id"].duplicated().any():
            raise ValueError(f"doc_id trùng trong run_id={run_id!r}, query_id={qid!r}")
        key = key_fn(qid)
        if key not in qrels:
            if on_missing_qrels == "skip":
                continue
            raise KeyError(f"Không có qrels cho query_id={qid!r} (khóa {key!r})")
        rels = qrels[key]
        ranked = dict(zip(g["rank"], g["doc_id"]))
        fr = first_relevant_rank(ranked, rels)
        rows.append(dict(
            run_id=run_id, query_id=qid, qrel_key=key, n_rel=sum(v > 0 for v in rels.values()),
            n_retrieved=len(g), first_rel_rank=float("nan") if fr is None else fr,
            status="found" if fr is not None else "not_in_topk",
            **{f"ndcg@{ndcg_k}": ndcg_at_k(ranked, rels, ndcg_k), f"rr@{rr_k}": rr_at_k(fr, rr_k)},
        ))
    return pd.DataFrame(rows)


def summarize(per_query: pd.DataFrame, ndcg_k: int = 10, rr_k: int = 10) -> pd.DataFrame:
    """Tổng hợp theo run_id: số truy vấn, nDCG@k trung bình, MRR@k, tỷ lệ truy vấn có tài liệu liên quan trong run."""
    g = per_query.groupby("run_id")
    return pd.DataFrame({
        "n_queries": g.size(),
        f"mean_ndcg@{ndcg_k}": g[f"ndcg@{ndcg_k}"].mean(),
        f"MRR@{rr_k}": g[f"rr@{rr_k}"].mean(),
        "frac_found_in_run": g["status"].apply(lambda s: (s == "found").mean()),
    }).reset_index()


def compute_delta(per_query: pd.DataFrame, pairs: pd.DataFrame, ndcg_k: int = 10, rr_k: int = 10) -> pd.DataFrame:
    """Δ = sau - trước cho từng cặp trong từng run_id.
    pairs: cột pair_id, query_id_original, query_id_switched. Truy vấn gốc theo ngôn ngữ kho do người gọi
    truyền qua cột query_id_original (nếu cần, tạo bảng pairs riêng cho từng kho)."""
    a = per_query.add_suffix("_before").rename(columns={"run_id_before": "run_id", "query_id_before": "query_id_original"})
    b = per_query.add_suffix("_after").rename(columns={"run_id_after": "run_id", "query_id_after": "query_id_switched"})
    m = pairs.merge(a, on="query_id_original").merge(b, on=["run_id", "query_id_switched"])
    m[f"delta_ndcg@{ndcg_k}"] = m[f"ndcg@{ndcg_k}_after"] - m[f"ndcg@{ndcg_k}_before"]
    m[f"delta_rr@{rr_k}"] = m[f"rr@{rr_k}_after"] - m[f"rr@{rr_k}_before"]
    m["delta_rank"] = m["first_rel_rank_after"] - m["first_rel_rank_before"]   # NaN nếu một phía không tìm thấy
    return m[["pair_id", "run_id", f"delta_ndcg@{ndcg_k}", f"delta_rr@{rr_k}", "delta_rank"]]


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="CSV: [run_id,] query_id, doc_id, rank, score")
    ap.add_argument("--qrels", required=True, help="pilot_candidates.tsv | qrels.csv (schema) | qrels.dev.small.tsv")
    ap.add_argument("--out", default="evaluation_results.csv")
    ap.add_argument("--ndcg-k", type=int, default=10)
    ap.add_argument("--rr-k", type=int, default=10)
    ap.add_argument("--skip-missing-qrels", action="store_true")
    a = ap.parse_args()
    sep = "\t" if a.run.endswith(".tsv") else ","
    run = pd.read_csv(a.run, sep=sep, dtype={"query_id": str, "doc_id": str})
    res = evaluate_run(run, load_qrels(a.qrels), a.ndcg_k, a.rr_k,
                       on_missing_qrels="skip" if a.skip_missing_qrels else "raise")
    res.to_csv(a.out, index=False)
    print(summarize(res, a.ndcg_k, a.rr_k).to_string(index=False))
    print(f"-> {a.out} ({len(res)} dòng)")


if __name__ == "__main__":
    main()
