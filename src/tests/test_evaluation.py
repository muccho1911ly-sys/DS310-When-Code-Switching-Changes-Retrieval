"""Kiểm thử evaluation.py bằng các ví dụ nhỏ tính tay. Chạy: pytest -q test_evaluation.py"""
import math
import pandas as pd
import pytest
import evaluation as ev

L2_3, L2_4 = math.log2(3), math.log2(4)   # = 1.58496, 2.0


def run_df(rows, run_id="r"):
    return pd.DataFrame([dict(run_id=run_id, query_id=q, doc_id=d, rank=r, score=100 - r) for q, d, r in rows])


def one(rows, qrels, **kw):
    return ev.evaluate_run(run_df(rows), qrels, key_fn=lambda q: q, **kw).iloc[0]


# --- tay: 1 tài liệu liên quan -------------------------------------------------
def test_relevant_at_rank1():
    r = one([("q", "a", 1), ("q", "b", 2)], {"q": {"a": 1}})
    assert r["ndcg@10"] == pytest.approx(1.0) and r["rr@10"] == 1.0 and r["first_rel_rank"] == 1 and r["status"] == "found"


def test_relevant_at_rank2():
    # DCG = 1/log2(3) = 0.63093 ; IDCG = 1 ; RR = 1/2
    r = one([("q", "x", 1), ("q", "a", 2)], {"q": {"a": 1}})
    assert r["ndcg@10"] == pytest.approx(1 / L2_3, abs=1e-6)
    assert r["ndcg@10"] == pytest.approx(0.6309, abs=1e-4)
    assert r["rr@10"] == 0.5


# --- không tìm thấy trong top-K -------------------------------------------------
def test_not_in_run_rank_is_nan_not_zero():
    r = one([("q", "x", 1), ("q", "y", 2)], {"q": {"a": 1}})
    assert math.isnan(r["first_rel_rank"]) and r["status"] == "not_in_topk"
    assert r["rr@10"] == 0.0 and r["ndcg@10"] == 0.0


def test_relevant_beyond_cutoff():
    # tài liệu liên quan ở hạng 11: nDCG@10 = 0, RR@10 = 0, nhưng RR@100 = 1/11, hạng vẫn là 11
    rows = [("q", f"x{i}", i) for i in range(1, 11)] + [("q", "a", 11)]
    r = one(rows, {"q": {"a": 1}})
    assert r["ndcg@10"] == 0.0 and r["rr@10"] == 0.0 and r["first_rel_rank"] == 11
    r100 = one(rows, {"q": {"a": 1}}, rr_k=100)
    assert r100["rr@100"] == pytest.approx(1 / 11)


# --- nhiều tài liệu liên quan ---------------------------------------------------
def test_two_found_of_three_relevant():
    # tìm thấy ở hạng 1 và 3, tổng 3 liên quan
    # DCG = 1 + 1/log2(4) = 1.5 ; IDCG = 1 + 1/log2(3) + 1/log2(4) = 2.13093 ; nDCG = 0.70392
    r = one([("q", "a", 1), ("q", "x", 2), ("q", "b", 3)], {"q": {"a": 1, "b": 1, "c": 1}})
    assert r["ndcg@10"] == pytest.approx(1.5 / (1 + 1 / L2_3 + 1 / L2_4), abs=1e-9)
    assert r["ndcg@10"] == pytest.approx(0.7039, abs=1e-4)
    assert r["rr@10"] == 1.0 and r["n_rel"] == 3


def test_graded_relevance_sanity():
    # gain tuyến tính. đúng thứ tự (2 rồi 1) -> 1.0 ; đảo thứ tự -> (1 + 2/log2(3)) / (2 + 1/log2(3)) = 0.8597
    qr = {"q": {"a": 2, "b": 1}}
    assert one([("q", "a", 1), ("q", "b", 2)], qr)["ndcg@10"] == pytest.approx(1.0)
    assert one([("q", "b", 1), ("q", "a", 2)], qr)["ndcg@10"] == pytest.approx((1 + 2 / L2_3) / (2 + 1 / L2_3), abs=1e-9)


def test_rank_column_is_authoritative_even_with_gaps():
    r = one([("q", "a", 3)], {"q": {"a": 1}})   # chỉ có hạng 3
    assert r["first_rel_rank"] == 3 and r["ndcg@10"] == pytest.approx(1 / L2_4)  # = 0.5


# --- MRR và tổng hợp -------------------------------------------------------------
def test_mrr_is_mean_of_rr():
    rows = [("q1", "a", 1), ("q2", "x", 1), ("q2", "a", 2), ("q3", "x", 1)]
    qr = {q: {"a": 1} for q in ("q1", "q2", "q3")}
    res = ev.evaluate_run(run_df(rows), qr, key_fn=lambda q: q)
    assert ev.mrr(res["rr@10"]) == pytest.approx((1 + 0.5 + 0) / 3)
    s = ev.summarize(res).iloc[0]
    assert s["MRR@10"] == pytest.approx(0.5) and s["frac_found_in_run"] == pytest.approx(2 / 3) and s["n_queries"] == 3


# --- lỗi đầu vào -----------------------------------------------------------------
def test_missing_qrels_raises_or_skips():
    with pytest.raises(KeyError):
        ev.evaluate_run(run_df([("q", "a", 1)]), {}, key_fn=lambda q: q)
    assert ev.evaluate_run(run_df([("q", "a", 1)]), {}, key_fn=lambda q: q, on_missing_qrels="skip").empty


def test_duplicate_doc_or_rank_raises():
    with pytest.raises(ValueError):
        ev.evaluate_run(run_df([("q", "a", 1), ("q", "a", 2)]), {"q": {"a": 1}}, key_fn=lambda q: q)
    with pytest.raises(ValueError):
        ev.evaluate_run(run_df([("q", "a", 1), ("q", "b", 1)]), {"q": {"a": 1}}, key_fn=lambda q: q)


def test_rank_zero_rejected():
    with pytest.raises(ValueError):
        ev.evaluate_run(run_df([("q", "a", 0)]), {"q": {"a": 1}}, key_fn=lambda q: q)


# --- qrels & ánh xạ query_id -----------------------------------------------------
def test_key_mapping():
    assert ev.qrel_key_from_query_id("524332") == "524332"
    assert ev.qrel_key_from_query_id("s524332-en") == "524332"
    assert ev.qrel_key_from_query_id("s524332-en-de-01-cs") == "524332"
    with pytest.raises(ValueError):
        ev.qrel_key_from_query_id("abc")


def test_load_qrels_pilot_tsv(tmp_path):
    p = tmp_path / "pilot.tsv"
    p.write_text("qid\tn_words_en\tn_words_de\tquery_en\tquery_de\tpositive_pids\n"
                 "524447\t6\t6\ta\tb\t7573433,7573434,7573435\n2\t3\t2\tc\td\t4339068\n", encoding="utf-8")
    q = ev.load_qrels(str(p))
    assert q["524447"] == {"7573433": 1, "7573434": 1, "7573435": 1} and q["2"] == {"4339068": 1}


def test_load_qrels_msmarco_4col(tmp_path):
    p = tmp_path / "qrels.dev.small.tsv"
    p.write_text("300674\t0\t7067032\t1\n300674\t0\t7067033\t1\n", encoding="utf-8")
    assert ev.load_qrels(str(p)) == {"300674": {"7067032": 1, "7067033": 1}}


# --- Δ ---------------------------------------------------------------------------
def test_compute_delta_sign_and_nan():
    qr = {"1": {"a": 1}}
    run = pd.concat([
        run_df([("s1-en", "a", 1)], "r"),                                  # trước: hạng 1
        run_df([("s1-en-de-01-cs", "x", 1), ("s1-en-de-01-cs", "a", 3)], "r"),   # sau: hạng 3
        run_df([("s1-de", "a", 2)], "r2"),                                  # kho khác
        run_df([("s1-en-de-01-cs", "x", 1)], "r2"),                         # sau: không tìm thấy
    ])
    res = ev.evaluate_run(run, qr)
    pairs = pd.DataFrame([dict(pair_id="p1", query_id_original="s1-en", query_id_switched="s1-en-de-01-cs")])
    d = ev.compute_delta(res, pairs).set_index("run_id")
    assert d.loc["r", "delta_rank"] == 2                       # dương = hạng xấu đi
    assert d.loc["r", "delta_ndcg@10"] == pytest.approx(0.5 - 1.0)   # 1/log2(4) - 1
    assert d.loc["r", "delta_rr@10"] == pytest.approx(1 / 3 - 1)
