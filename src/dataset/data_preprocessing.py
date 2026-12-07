#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H02 — mMARCO EN–DE: build a reproducible pilot aligned with TR03.

Usage
-----
Quick check (no corpus):
  python data_preprocessing.py --candidates pilot_candidates.tsv --queries-only --output-dir H02_preview
Full pilot, with the two *full* source collections and official qrels:
  python data_preprocessing.py --candidates pilot_candidates.tsv \
    --en-collection english_collection.tsv --de-collection german_collection.tsv \
    --source-qrels qrels.dev.small.tsv --output-dir H02_outputs

The script reads 8.8M EN/DE passage pairs in streaming mode. It uses qrels
inherited from mMARCO/MS MARCO; unjudged documents MUST NOT be called negatives.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
import zipfile
from collections import Counter
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path

CANDIDATE_COLS = ["qid", "n_words_en", "n_words_de", "query_en", "query_de", "positive_pids"]
QUERY_COLS = ["query_id", "seed_id", "qid_source", "lang", "text", "query_type", "pair_id"]
DOC_COLS = ["doc_id", "lang", "text", "had_encoding_error", "suspect_after_fix", "is_qrels_positive"]
QREL_COLS = ["seed_id", "pid", "relevance", "label_source", "pid_status"]
EXPECTED_FULL_ROWS = 8_841_823


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized(text: str) -> str:
    # Do not lowercase, translate, remove punctuation, or perform stemming.
    return unicodedata.normalize("NFC", " ".join(text.split()))


def load_candidates(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing H01 candidates: {path}")
    rows, seen_ids = [], set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None or not set(CANDIDATE_COLS).issubset(reader.fieldnames):
            raise ValueError(f"Incorrect H01 candidate columns: {reader.fieldnames}")
        for lineno, rec in enumerate(reader, 2):
            qid = str(rec["qid"]).strip()
            if not qid.isdecimal() or qid in seen_ids:
                raise ValueError(f"Duplicate/invalid qid {qid!r} at line {lineno}")
            seen_ids.add(qid)
            positives = [s.strip() for s in rec["positive_pids"].split(",") if s.strip()]
            if not positives or any(not pid.isdecimal() for pid in positives):
                raise ValueError(f"Invalid positive_pids for {qid}")
            if len(set(positives)) != len(positives):
                raise ValueError(f"Duplicate positive pid for {qid}")
            en, de = normalized(rec["query_en"]), normalized(rec["query_de"])
            if not en or not de:
                raise ValueError(f"Blank EN/DE query for {qid}")
            rows.append({"qid": qid, "en": en, "de": de,
                         "en_raw": rec["query_en"], "de_raw": rec["query_de"],
                         "pids": positives})
    if not rows:
        raise ValueError("No rows in H01 candidate file")
    return rows


def extract_h01(h01_zip: Path, output_dir: Path) -> Path:
    if not h01_zip.is_file():
        raise FileNotFoundError(f"H01 ZIP not found: {h01_zip}")
    with zipfile.ZipFile(h01_zip) as z:
        matches = [n for n in z.namelist() if n.endswith("pilot_candidates.tsv") and not n.endswith("/")]
        if len(matches) != 1:
            raise ValueError(f"Expected one pilot_candidates.tsv, found {matches}")
        raw = z.read(matches[0])
    dest = output_dir / "_working_candidates.tsv"
    dest.write_bytes(raw)
    return dest


def read_source_qrels(path: Path):
    qrels = {}
    count = 0
    with path.open("r", encoding="utf-8-sig") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) == 4:
                qid, _, pid, rel = cols
            elif len(cols) == 3:
                qid, pid, rel = cols
            else:
                raise ValueError(f"Unexpected qrels format line {ln}: {len(cols)} fields")
            if not qid.isdecimal() or not pid.isdecimal() or int(rel) <= 0:
                raise ValueError(f"Malformed positive qrel line {ln}")
            qrels.setdefault(qid, set()).add(pid)
            count += 1
    return qrels, count


def csv_write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def split_map(selected, rng_seed):
    """Exact 50/20/30 seed split for this pilot; deterministic per seed."""
    ordered = sorted((r["qid"] for r in selected), key=lambda qid:
                     hashlib.sha256(f"H02-split:{rng_seed}:{qid}".encode()).digest())
    n = len(ordered)
    n_discovery = round(n * .5)
    n_development = round(n * .2)
    return {qid: ("discovery" if i < n_discovery else
                  "development" if i < n_discovery + n_development else
                  "confirmation") for i, qid in enumerate(ordered)}


def repair_text(raw: str, repair: str):
    if repair == "ftfy":
        try:
            import ftfy
            from ftfy.badness import is_bad
        except ImportError as ex:
            raise RuntimeError("Install ftfy: pip install 'ftfy>=6.3,<7' ") from ex
        fixed_encoding = ftfy.fix_encoding(raw)
        # Only apply other conservative surface cleanup after encoding repair.
        fixed = normalized(ftfy.fix_text(fixed_encoding))
        had_error = int(fixed_encoding != raw or "\ufffd" in raw)
        suspect = int(bool(is_bad(fixed) or "\ufffd" in fixed))
    elif repair == "none":
        fixed = normalized(raw)
        had_error = int("\ufffd" in raw)
        suspect = int("\ufffd" in fixed)
    else:
        raise ValueError(repair)
    return fixed, had_error, suspect


def decode_passage(raw_line: bytes, ln: int, lang: str):
    line = raw_line.rstrip(b"\r\n")
    try:
        pid_bytes, text_bytes = line.split(b"\t", 1)
    except ValueError:
        raise ValueError(f"{lang} corpus line {ln}: no tab separator") from None
    try:
        pid = pid_bytes.decode("ascii")
    except UnicodeDecodeError:
        raise ValueError(f"{lang} corpus line {ln}: invalid pid bytes") from None
    if not pid.isdecimal():
        raise ValueError(f"{lang} corpus line {ln}: pid={pid!r} is not numeric")
    return pid, text_bytes.decode("utf-8", errors="replace")


def scan_and_sample(en_path: Path, de_path: Path, selected_positive_ids: set,
                    candidate_positive_ids: set, n_background: int, random_seed: int,
                    expected_rows: int, repair: str):
    """One pass over 2 parallel TSV files; verify PID-by-PID alignment, reservoir background."""
    rng = random.Random(random_seed)
    selected = {}  # pid -> (en, de)
    background = {}  # pid -> (en, de)
    reservoir_ids = []
    seen_background = 0
    count = 0
    digests = {"en": hashlib.sha256(), "de": hashlib.sha256()}
    with en_path.open("rb") as en, de_path.open("rb") as de:
        for count, (raw_en, raw_de) in enumerate(zip_longest(en, de), 1):
            if raw_en is None or raw_de is None:
                raise ValueError(f"Collections have unequal line counts at line {count}")
            digests["en"].update(raw_en)
            digests["de"].update(raw_de)
            pid_en, text_en = decode_passage(raw_en, count, "en")
            pid_de, text_de = decode_passage(raw_de, count, "de")
            if pid_en != pid_de:
                raise ValueError(f"Collection alignment mismatch at line {count}: EN {pid_en}, DE {pid_de}")
            pid = pid_en
            if pid in candidate_positive_ids:
                if pid in selected:
                    raise ValueError(f"Duplicate positive pid {pid}")
                selected[pid] = (text_en, text_de)
            elif n_background:
                # Samples only unjudged documents. 'background' is NOT a hard-negative set.
                seen_background += 1
                if len(reservoir_ids) < n_background:
                    reservoir_ids.append(pid)
                    background[pid] = (text_en, text_de)
                else:
                    index = rng.randrange(seen_background)
                    if index < n_background:
                        del background[reservoir_ids[index]]
                        reservoir_ids[index] = pid
                        background[pid] = (text_en, text_de)
            if count % 2_000_000 == 0:
                print(f"  Streaming validated {count:,} EN/DE passage pairs", flush=True)
    if expected_rows and count != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} rows per corpus, found {count:,}")
    missing = candidate_positive_ids - set(selected)
    if missing:
        raise ValueError(f"{len(missing)} missing H01 positive pids, examples: {sorted(missing)[:10]}")
    missing_pilot = selected_positive_ids - set(selected)
    if missing_pilot:
        raise AssertionError(f"Pilot positives absent: {list(missing_pilot)[:10]}")
    pooled = {**selected, **background}
    document_rows = []
    suspect_positives = []
    count_encoding_errors, count_suspect = Counter(), Counter()
    for pid in sorted(pooled, key=int):
        for lang, raw in zip(("en", "de"), pooled[pid]):
            fixed, had_error, suspect = repair_text(raw, repair)
            if not fixed:
                raise ValueError(f"Blank document after normalization: {pid} ({lang})")
            is_positive = int(pid in selected_positive_ids)
            if suspect and is_positive:
                suspect_positives.append((pid, lang))
            count_encoding_errors[lang] += had_error
            count_suspect[lang] += suspect
            document_rows.append({"doc_id": pid, "lang": lang, "text": fixed,
                                  "had_encoding_error": had_error,
                                  "suspect_after_fix": suspect,
                                  "is_qrels_positive": is_positive})
    assert len(document_rows) == 2 * len(pooled)
    return document_rows, {
        "full_corpus_rows_per_language": count,
        "full_corpus_ids_aligned": True,
        "positive_pids_in_candidate_pool": len(candidate_positive_ids),
        "candidate_positive_pids_in_collection": len(selected),
        "random_background_pids": len(background),
        "background_unjudged_note": "Not marked in qrels; cannot assume negative or hard-negative",
        "total_document_pids": len(pooled),
        "document_rows": len(document_rows),
        "document_had_encoding_error": dict(count_encoding_errors),
        "document_suspect_after_fix": dict(count_suspect),
        "positive_documents_suspect_after_fix": suspect_positives[:100],
        "positive_documents_suspect_count": len(suspect_positives),
        "source_sha256": {"english_collection.tsv": digests["en"].hexdigest(),
                          "german_collection.tsv": digests["de"].hexdigest()},
    }


def report_md(stats):
    return f"""# H02 — Báo cáo chất lượng dữ liệu EN–DE

## 1. Nguồn và phạm vi

- Nguồn truy vấn: `pilot_candidates.tsv` (H01), **{stats['candidate_query_count']:,}** cặp ứng viên EN–DE.
- Nguồn nhãn: qrels dương MS MARCO `dev.small`, kế thừa theo `pid` (**không có nhãn âm được xác nhận**).
- Bộ pilot: **{stats['pilot_query_count']:,}** seed, gồm {stats['queries_rows']:,} truy vấn EN/DE.
- Bộ qrels pilot: **{stats['qrels_rows']:,}** liên kết seed–passage dương.
- Độ dài truy vấn EN/DE, cặp dịch và qrels được giữ nguyên về ý nghĩa; chỉ chuẩn hóa Unicode NFC và khoảng trắng.

## 2. Toàn vẹn dữ liệu

| Kiểm tra | Kết quả |
|---|---|
| Trùng qid nguồn H01 | 0 |
| Trùng `query_id` sau tạo | 0 |
| Trùng `(seed_id, pid)` trong qrels | 0 |
| Thiếu truy vấn EN/DE | 0 |
| qrels của H01 so với file gốc | {stats['qrels_verified_text']} |
| Số passage trong corpus mỗi ngôn ngữ | {stats['full_corpus_rows_text']} |
| Thứ tự `pid` EN/DE | {stats['pid_alignment_text']} |
| `pid` dương thiếu trong corpus | {stats['missing_positive_text']} |
| Document rows | {stats['document_rows_text']} |

## 3. Chia tập theo nhu cầu thông tin (seed)

| Split | Số seed |
|---|---:|
| Discovery | {stats['split_counts'].get('discovery', 0)} |
| Development | {stats['split_counts'].get('development', 0)} |
| Confirmation | {stats['split_counts'].get('confirmation', 0)} |

Không được dùng dữ liệu `confirmation` để điều chỉnh mô hình hoặc lựa chọn giả thuyết trong giai đoạn phát triển.

## 4. Chất lượng passage

- Số `pid` trong bộ corpus pilot: {stats['corpus_pids_text']}.
- Bao gồm passage dương thuộc **tất cả** 5.283 truy vấn ứng viên H01, cộng passage nền lấy mẫu ngẫu nhiên cố định (nếu yêu cầu).
- Văn bản passage chỉ lưu cục bộ. `is_qrels_positive=0` có nghĩa **không được phán định dương đối với bộ seed pilot đang xét**, KHÔNG phải nhãn âm.
- `had_encoding_error`: {stats['encoding_error_text']}.
- `suspect_after_fix`: {stats['suspect_text']}.
- Passage dương pilot còn nghi lỗi mã hóa sau sửa: {stats['suspect_pos_text']}.
- Chiến lược sửa văn bản: `{stats['repair']}`. Cờ phát hiện này không bảo đảm trùng tuyệt đối với thuật toán `verify_content.py` của H01 (chưa có source code trong ZIP); những trường hợp còn nghi lỗi cần đối chiếu thủ công.

## 5. Giới hạn và trạng thái hoàn thành

- {stats['completion_text']}
- Qrels của kho tiếng Đức được **kế thừa theo ID và có điều kiện giả định bản dịch bảo toàn nghĩa**, chưa được kiểm định lại toàn bộ bởi người gán nhãn.
- Corpus pilot không đại diện chất lượng retrieval toàn kho 8.841.823 passage: không dùng metric của corpus rút gọn để kết luận hiệu năng toàn bộ mMARCO.
- Passage nền là unjudged, có thể chứa tài liệu liên quan chưa được chú thích; không dùng làm hard negative được xác nhận.
- Giữ hash/phiên bản nguồn trong `dataset_metadata.json`. Không đưa văn bản tài liệu lên repository công khai vì điều khoản MS MARCO.
"""


def main(argv=None):
    a = argparse.ArgumentParser(description="H02: mMARCO EN–DE pilot preprocessing consistent with TR03")
    a.add_argument("--h01-zip", type=Path, help="H01 ZIP containing pilot_candidates.tsv")
    a.add_argument("--candidates", type=Path, help="Direct path to H01 pilot_candidates.tsv")
    a.add_argument("--en-collection", type=Path)
    a.add_argument("--de-collection", type=Path)
    a.add_argument("--source-qrels", type=Path, help="Official data/qrels.dev.small.tsv")
    a.add_argument("--n-pilot", type=int, default=50, help="Number of candidate query seeds; 0 selects all")
    a.add_argument("--n-background", type=int, default=1000, help="Number of extra unjudged passage IDs (not negatives)")
    a.add_argument("--seed", type=int, default=2026)
    a.add_argument("--expected-rows", type=int, default=EXPECTED_FULL_ROWS,
                   help="Check full corpus size; 0 disables for synthetic tests only")
    a.add_argument("--repair", choices=["ftfy", "none"], default="ftfy")
    a.add_argument("--queries-only", action="store_true", help="Preview queries/qrels; NO documents output")
    a.add_argument("--output-dir", type=Path, default=Path("H02_outputs"))
    args = a.parse_args(argv)
    if (args.h01_zip is None) == (args.candidates is None):
        a.error("Supply exactly one of --h01-zip or --candidates")
    if args.n_pilot < 0 or args.n_background < 0 or args.expected_rows < 0:
        a.error("Numerical limits must be non-negative")
    if not args.queries_only and (not args.en_collection or not args.de_collection):
        a.error("Full H02 requires --en-collection and --de-collection (full mMARCO sources)")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = (extract_h01(args.h01_zip, args.output_dir)
                      if args.h01_zip else args.candidates)
    rows = load_candidates(candidate_path)
    print(f"H01 valid candidate seeds: {len(rows):,}")
    rng = random.Random(args.seed)
    selected = rng.sample(rows, min(args.n_pilot, len(rows))) if args.n_pilot else list(rows)
    selected.sort(key=lambda rec: int(rec["qid"]))
    splits = split_map(selected, args.seed)
    all_positive_ids = set(pid for rec in rows for pid in rec["pids"])
    pilot_positive_ids = set(pid for rec in selected for pid in rec["pids"])
    qrels_verification = "Chưa cung cấp qrels gốc; sử dụng danh sách dương từ H01"
    qrel_file_sha = None
    if args.source_qrels:
        external, n_qrels = read_source_qrels(args.source_qrels)
        problems = []
        for rec in rows:
            if external.get(rec["qid"], set()) != set(rec["pids"]):
                problems.append(rec["qid"])
        if problems:
            raise ValueError(f"H01 candidate qrels mismatch official qrels; qids={problems[:10]}")
        qrels_verification = f"PASS: {len(rows):,} candidate seeds matched ({n_qrels:,} source qrel rows)"
        qrel_file_sha = sha256_file(args.source_qrels)
    queries, qrels, audits, seeds = [], [], [], []
    for rec in selected:
        seed_id = f"s{rec['qid']}"
        for lang in ("en", "de"):
            queries.append({"query_id": f"{seed_id}-{lang}", "seed_id": seed_id,
                            "qid_source": rec["qid"], "lang": lang,
                            "text": rec[lang], "query_type": "original", "pair_id": ""})
            audits.append({"seed_id": seed_id, "lang": lang,
                           "raw_text": rec[f"{lang}_raw"], "normalized_text": rec[lang],
                           "changed": int(rec[f"{lang}_raw"] != rec[lang])})
        for pid in rec["pids"]:
            qrels.append({"seed_id": seed_id, "pid": pid, "relevance": 1,
                          "label_source": "inherited", "pid_status": "main"})
        seeds.append({"seed_id": seed_id, "qid_source": rec["qid"],
                      "split": splits[rec["qid"]], "n_positive": len(rec["pids"])})
    assert len(queries) == 2*len(selected)
    assert len(qrels) == len(set((r["seed_id"],r["pid"]) for r in qrels))
    assert len({r["query_id"] for r in queries}) == len(queries)
    csv_write(args.output_dir / "queries.csv", QUERY_COLS, queries)
    csv_write(args.output_dir / "qrels.csv", QREL_COLS, qrels)
    csv_write(args.output_dir / "pilot_seed_selection.csv", ["seed_id","qid_source","split","n_positive"], seeds)
    csv_write(args.output_dir / "query_normalization_audit.csv", ["seed_id","lang","raw_text","normalized_text","changed"], audits)
    corpus_stats = None
    if not args.queries_only:
        for p in (args.en_collection, args.de_collection):
            if not p.is_file():
                raise FileNotFoundError(f"Missing collection {p}")
        print("Processing full EN+DE collections in parallel, constant-size reservoir ...", flush=True)
        documents, corpus_stats = scan_and_sample(args.en_collection, args.de_collection,
                    pilot_positive_ids, all_positive_ids, args.n_background, args.seed,
                    args.expected_rows, args.repair)
        csv_write(args.output_dir / "documents.csv", DOC_COLS, documents)
        print(f"Saved {len(documents):,} document rows ({len(documents)//2:,} PIDs)")
    else:
        # Prevent accidentally reusing a previous documents.csv as if it matched this run.
        (args.output_dir / "documents.csv").unlink(missing_ok=True)
    count_splits = Counter(splits.values())
    report = {
        "status": "PREVIEW_ONLY" if args.queries_only else "H02_FULL_PILOT_PREPARED",
        "candidate_query_count": len(rows),
        "candidate_positive_judgements": sum(len(rec["pids"]) for rec in rows),
        "candidate_positive_unique_pids": len(all_positive_ids),
        "pilot_query_count": len(selected),
        "queries_rows": len(queries), "qrels_rows": len(qrels),
        "split_counts": dict(count_splits),
        "qrels_verified_text": qrels_verification,
        "full_corpus_rows_text": f"{corpus_stats['full_corpus_rows_per_language']:,}" if corpus_stats else "Chưa nạp (queries-only)",
        "pid_alignment_text": "PASS: 100% thứ tự PID khớp" if corpus_stats else "Chưa kiểm tra trong lượt này",
        "missing_positive_text": "0" if corpus_stats else "Chưa kiểm tra",
        "document_rows_text": f"{corpus_stats['document_rows']:,}" if corpus_stats else "Chưa có",
        "corpus_pids_text": f"{corpus_stats['total_document_pids']:,}" if corpus_stats else "Chưa có",
        "encoding_error_text": str(corpus_stats['document_had_encoding_error']) if corpus_stats else "Chưa kiểm tra",
        "suspect_text": str(corpus_stats['document_suspect_after_fix']) if corpus_stats else "Chưa kiểm tra",
        "suspect_pos_text": str(corpus_stats['positive_documents_suspect_count']) if corpus_stats else "Chưa kiểm tra",
        "repair": args.repair,
        "completion_text": ("Đây là bản kiểm tra nhanh, **chưa hoàn thành H02** vì thiếu văn bản tài liệu."
                            if args.queries_only else
                            "Đã có 3 bảng queries/documents/qrels và các kiểm tra toàn vẹn trên corpus gốc; chỉ phù hợp pilot retrieval, chưa phải đánh giá toàn kho."),
    }
    (args.output_dir / "data_quality_report.md").write_text(report_md(report), encoding="utf-8")
    (args.output_dir / "data_quality.json").write_text(json.dumps({**report,
           "full_corpus_checks": corpus_stats}, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": "unicamp-dl/mmarco, v2 data/google/", "h01_candidate_sha256": sha256_file(candidate_path),
        "source_qrels_sha256": qrel_file_sha,
        "source_collection_paths": ({"en": str(args.en_collection), "de": str(args.de_collection)}
                                   if not args.queries_only else None),
        "full_source_sha256": corpus_stats["source_sha256"] if corpus_stats else None,
        "seed": args.seed, "n_pilot": len(selected),
        "n_background": args.n_background if not args.queries_only else None,
        "normalization": "Unicode NFC + whitespace collapse; no lowercase/stemming",
        "repair": args.repair,
        "schema": "TR03 (seed_id=s{qid}, query_id=s{qid}-en/de, doc key=(doc_id,lang))",
        "qrels_status": "MS MARCO dev.small positives inherited across language; DE conditionally valid",
        "corpus_scope": ("H01 candidate-positive PID pool + reservoir of unjudged source PIDs"
                          if not args.queries_only else "none"),
        "publishing_warning": "Do NOT distribute documents.csv text or full source collections publicly.",
    }
    (args.output_dir / "dataset_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.h01_zip:
        candidate_path.unlink(missing_ok=True)
    print(json.dumps({"status": report["status"], "pilot_seeds":len(selected),
                      "queries":len(queries), "qrels":len(qrels),
                      "documents":corpus_stats["document_rows"] if corpus_stats else 0,
                      "output":str(args.output_dir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
