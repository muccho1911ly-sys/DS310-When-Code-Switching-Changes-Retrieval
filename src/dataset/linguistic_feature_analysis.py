#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H03: linguistic characterization of mMARCO EN/DE queries.

No retrieval and no generation of switched queries. Word alignments are proposals.
All character offsets are half-open and refer to the original H02 query text.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import platform
import re
import unicodedata
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandas as pd

CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
FUNCTION_POS = {"ADP", "DET", "AUX", "CCONJ", "SCONJ", "PRON", "PART"}
REQUIRED = {"query_id", "seed_id", "qid_source", "lang", "text"}

SCHEMA_ROWS = [
    ("seed_id", "str", "required", "H02", "Stable information need; group key", "s524332"),
    ("query_id", "str", "required", "H02", "Original query ID", "s524332-en"),
    ("qid_source", "str/int", "required", "H02", "Source mMARCO query ID", "524332"),
    ("lang", "enum(en,de)", "required", "H02", "Query language", "en"),
    ("phrase_id", "str", "required", "H03", "Unique candidate ID within H03 output", "s524332-en-p0001"),
    ("span_text", "str", "required", "H03", "Proposed EN/DE phrase, not yet code-switched", "headaches"),
    ("char_start", "int", "required", "H03", "Zero-based inclusive start in H02 text", "9"),
    ("char_end", "int", "required", "H03", "Zero-based exclusive end in H02 text", "18"),
    ("pos_pattern", "str", "required", "H03", "Universal POS tags of words in span", "NOUN"),
    ("head_pos", "str", "required", "H03", "Syntactic head POS, if parser identified one", "NOUN"),
    ("span_type", "enum", "required", "H03", "named_entity / noun_phrase / verb_phrase / content_word / function_word", "noun_phrase"),
    ("entity_label", "str/blank", "optional", "H03", "NER tag only if entity pipeline produced this span", "ORG"),
    ("n_words", "int", "required", "H03", "spaCy word-token count (not subword count)", "2"),
    ("rel_pos", "float[0,1]", "required", "H03", "char_start / len(query text)", "0.20"),
    ("pos_quality", "enum", "required", "H03", "auto_spacy; requires human review for challenging examples", "auto_spacy"),
    ("alignment_method", "str", "optional", "H03", "simalign_itermax_auto if optional alignment enabled", "simalign_itermax_auto"),
    ("alignment_status", "enum", "optional", "H03", "candidate_unverified; not a gold translation pair", "candidate_unverified"),
    ("n_sub_before", "int", "optional", "TR01/T04", "Tokenizer/model-specific, not a linguistic span field", "4"),
    ("n_sub_after", "int", "optional", "TR01/T04", "Tokenizer/model-specific on code-switched query", "5"),
    ("pair_id", "str", "H04 only", "H04/TR03", "Identifier for validated original/switched pair", "s524332-en-de-01"),
    ("meaning_preserved", "yes/no/unsure", "H04 only", "H04", "Human judgement, never auto-filled by alignment", "yes"),
    ("naturalness", "hard_to_accept/awkward/acceptable", "H04 only", "H04", "Human judgement for actual switched query", "acceptable"),
    ("relevance_preserved", "yes/no/unsure", "H04 only", "H04", "Human judgement of information need", "yes"),
]




def make_schema(out_dir: Path) -> None:
    pd.DataFrame(SCHEMA_ROWS, columns=["field", "type", "required_at", "source", "meaning", "example"]).to_csv(out_dir / "annotation_schema.csv", index=False, encoding="utf-8-sig")


def load_queries(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu H02 queries.csv tại: {path}")
    data = pd.read_csv(path, dtype={"query_id": "string", "seed_id": "string", "qid_source": "string", "lang": "string", "text": "string"})
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"H02 queries.csv thiếu cột: {sorted(missing)}")
    if data["query_id"].isna().any() or data["text"].isna().any():
        raise ValueError("H02 queries.csv chứa query_id hoặc text rỗng")
    if data["query_id"].duplicated().any():
        raise ValueError("H02 queries.csv có query_id trùng")
    data = data[data["lang"].isin(["en", "de"])].copy()
    if data.empty:
        raise ValueError("Không có query en/de để phân tích")
    if data.groupby(["seed_id", "lang"]).size().gt(1).any():
        raise ValueError("Một seed_id có nhiều hơn một query trong cùng ngôn ngữ")
    return data


def select_queries(data: pd.DataFrame, n_seeds: int, seed: int, preferred: list[str] | None = None) -> pd.DataFrame:
    both = data.groupby("seed_id")["lang"].agg(lambda x: set(x)).loc[lambda s: s.map(lambda v: {'en','de'}.issubset(v))].index.tolist()
    if not both:
        raise ValueError("Không tồn tại cặp truy vấn Anh-Đức hoàn chỉnh")
    if n_seeds == 0 or n_seeds >= len(both):
        chosen = set(both)
    else:
        preferred = [s for s in (preferred or []) if s in both]
        preferred = list(dict.fromkeys(preferred))[:n_seeds]
        ranked = sorted(both, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
        chosen = set((preferred + [s for s in ranked if s not in preferred])[:n_seeds])
    out = data[data.seed_id.isin(chosen)].copy()
    return out.sort_values(["seed_id", "lang"], kind="stable").reset_index(drop=True)


def linguistic_class(pos: str) -> str:
    if pos in CONTENT_POS: return "content_word"
    if pos in FUNCTION_POS: return "function_word"
    return "other"


def token_rows(doc, query_row: dict) -> list[dict]:
    rows = []
    for tok in doc:
        if tok.is_space:
            continue
        rows.append({
            "query_id": query_row["query_id"], "seed_id": query_row["seed_id"], "lang": query_row["lang"],
            "token_index": tok.i, "text": tok.text,
            "char_start": tok.idx, "char_end": tok.idx + len(tok.text),
            "lemma": tok.lemma_, "pos": tok.pos_, "tag": tok.tag_,
            "dep": tok.dep_, "head_token_index": tok.head.i,
            "entity_iob": tok.ent_iob_, "entity_label": tok.ent_type_,
            "lexical_class": linguistic_class(tok.pos_),
            "is_stop": bool(tok.is_stop), "is_punctuation": bool(tok.is_punct)
        })
    return rows


def _span_phrases(doc, row: dict, max_phrase_tokens: int) -> list[dict]:
    # One candidate for each unique (start,end) with evidence priority.
    ranked = {}
    rank = {"named_entity": 0, "noun_phrase": 1, "verb_phrase": 2, "content_word": 3, "function_word": 4}
    def add(span, kind: str, entity_label=""):
        span_tokens = [t for t in span if not t.is_space and not t.is_punct]
        if not span_tokens or len(span_tokens) > max_phrase_tokens:
            return
        if span[0].is_punct or span[-1].is_punct:
            return
        # A source span is not validated as replaceable or meaning-preserving.
        a,b = span.start_char, span.end_char
        if not doc.text[a:b].strip():
            return
        head = span.root
        payload = {
            "query_id": row["query_id"], "seed_id": row["seed_id"], "qid_source": row["qid_source"],
            "lang": row["lang"], "query_text": doc.text,
            "span_text": doc.text[a:b], "char_start": a, "char_end": b,
            "span_type": kind, "entity_label": entity_label,
            "pos_pattern": " ".join(t.pos_ for t in span_tokens), "head_pos": head.pos_,
            "n_words": len(span_tokens), "rel_pos": round(a/max(len(doc.text),1),6),
            "pos_quality": "auto_spacy", "validation_status": "unreviewed",
        }
        key = (a,b)
        if key not in ranked or rank[kind] < rank[ranked[key]["span_type"]]: ranked[key] = payload
    for ent in doc.ents: add(ent, "named_entity", ent.label_)
    try:
        for chunk in doc.noun_chunks: add(chunk, "noun_phrase")
    except ValueError:
        pass
    for tok in doc:
        if tok.pos_ == "VERB":
            members = list(tok.subtree)
            if members and len(members) <= max_phrase_tokens:
                start,end = min(x.i for x in members),max(x.i for x in members)+1
                if start <= tok.i < end: add(doc[start:end], "verb_phrase")
        if tok.is_punct or tok.is_space: continue
        kind = linguistic_class(tok.pos_)
        if kind in ("content_word", "function_word"):
            add(doc[tok.i:tok.i+1], kind)
    result = sorted(ranked.values(), key=lambda x:(x['char_start'],x['char_end'],rank[x['span_type']]))
    for i, r in enumerate(result,1):r['phrase_id'] = f"{row['query_id']}-p{i:04d}"
    return result


def _iter_docs(selected: pd.DataFrame, nlp_en, nlp_de, batch: int):
    for lang, nlp in [("en",nlp_en),("de",nlp_de)]:
        sub = selected[selected.lang.eq(lang)]
        records = sub.to_dict('records')
        for row, doc in zip(records, nlp.pipe([r['text'] for r in records], batch_size=batch)):
            yield row,doc


def _check_offsets(token_df: pd.DataFrame, phrase_df: pd.DataFrame, query_lookup: dict):
    for frame, which in [(token_df,'text'),(phrase_df,'span_text')]:
        if frame.empty: continue
        for r in frame.to_dict('records'):
            s=query_lookup[r['query_id']]
            if s[int(r['char_start']):int(r['char_end'])] != r[which]:
                raise AssertionError(f"Offset mismatch {r['query_id']} {r[which]!r}")


def auto_word_alignments(queries_selected: pd.DataFrame, phrases: pd.DataFrame,
                         nlp_en, nlp_de, n_pairs: int, seed: int) -> pd.DataFrame:
    cols = ['seed_id','query_id_en','query_id_de','source_phrase_id','span_en','en_char_start','en_char_end',
            'span_de','de_char_start','de_char_end','en_token_ids','de_token_ids',
            'alignment_method','alignment_status','needs_human_review']
    if n_pairs <= 0:
        return pd.DataFrame(columns=cols)
    try:
        from simalign import SentenceAligner
    except ImportError as e:
        raise RuntimeError("Bạn bật --alignment-seeds nhưng chưa cài simalign: pip install simalign") from e
    aligner = SentenceAligner(model="bert", token_type="bpe", matching_methods="mai")
    seeded = queries_selected.pivot(index="seed_id", columns="lang", values="text").dropna(subset=['en','de'])
    ordered = sorted(seeded.index, key=lambda sid: hashlib.sha256(f'{seed}:{sid}:alignment'.encode()).hexdigest())
    seeded=seeded.loc[ordered[:n_pairs]]
    byseed=phrases[(phrases.lang=='en') & phrases.span_type.isin(['named_entity','noun_phrase','content_word'])].groupby('seed_id')
    rows=[]
    for sid,values in seeded.iterrows():
        den, dde = nlp_en(values['en']),nlp_de(values['de'])
        wens=[t for t in den if not t.is_space and not t.is_punct]
        wdes=[t for t in dde if not t.is_space and not t.is_punct]
        if not wens or not wdes:continue
        raw=aligner.get_word_aligns([t.text for t in wens],[t.text for t in wdes])
        pairs=raw.get('itermax',[])
        links=collections.defaultdict(set)
        for i,j in pairs:links[i].add(j)
        if sid not in byseed.groups:continue
        for p in byseed.get_group(sid).to_dict('records'):
            src=[i for i,t in enumerate(wens) if t.idx>=p['char_start'] and (t.idx+len(t))<=p['char_end']]
            if not src or not all(links.get(i) for i in src):continue
            target=sorted(set().union(*(links[i] for i in src)))
            if len(target)>6 or target!=list(range(target[0],target[-1]+1)):continue
            ts=wdes[target[0]].idx;te=wdes[target[-1]].idx+len(wdes[target[-1]])
            rows.append({
                'seed_id':sid,'query_id_en':queries_selected[(queries_selected.seed_id==sid)&(queries_selected.lang=='en')].iloc[0].query_id,'query_id_de':queries_selected[(queries_selected.seed_id==sid)&(queries_selected.lang=='de')].iloc[0].query_id,
                'source_phrase_id':p['phrase_id'],'span_en':p['span_text'],
                'en_char_start':p['char_start'],'en_char_end':p['char_end'],
                'span_de':dde.text[ts:te], 'de_char_start':ts,'de_char_end':te,
                'en_token_ids':','.join(map(str,src)),'de_token_ids':','.join(map(str,target)),
                'alignment_method':'simalign_itermax_auto',
                'alignment_status':'candidate_unverified','needs_human_review':1,
            })
    return pd.DataFrame(rows,columns=cols)



def _save_tables_and_figures(selected: pd.DataFrame, tokens: pd.DataFrame,
                             phrases: pd.DataFrame, align: pd.DataFrame, out: Path, review_n: int):
    """Only descriptive CSVs, PNGs and a human-review template; no scientific conclusions."""
    word_tokens = tokens[~tokens["is_punctuation"]].copy()
    word_tokens = word_tokens[~word_tokens["pos"].eq("SPACE")]

    def grouped(frame, cols, fname):
        result = frame.groupby(cols, dropna=False).size().reset_index(name="count")
        result.to_csv(out / fname, index=False, encoding="utf-8-sig")
        return result

    pos = grouped(word_tokens, ["lang", "pos"], "pos_distribution.csv")
    lexical = grouped(word_tokens, ["lang", "lexical_class"], "lexical_class_distribution.csv")
    ptypes = grouped(phrases, ["lang", "span_type"], "phrase_type_distribution.csv")
    ner = grouped(phrases.loc[phrases["span_type"].eq("named_entity")],
                  ["lang", "entity_label"], "ner_distribution.csv")
    # Normalized shares are preferable to raw counts when query lengths differ by language.
    pos_rate = pos.copy()
    if not pos_rate.empty:
        pos_rate["percentage"] = 100 * pos_rate["count"] / pos_rate.groupby("lang")["count"].transform("sum")
    else:
        pos_rate["percentage"] = pd.Series(dtype=float)
    pos_rate.to_csv(out / "pos_distribution_percentage.csv", index=False, encoding="utf-8-sig")
    ptypes_rate = ptypes.copy()
    if not ptypes_rate.empty:
        ptypes_rate["percentage"] = 100 * ptypes_rate["count"] / ptypes_rate.groupby("lang")["count"].transform("sum")
    else:
        ptypes_rate["percentage"] = pd.Series(dtype=float)
    ptypes_rate.to_csv(out / "phrase_type_percentage.csv", index=False, encoding="utf-8-sig")

    if not phrases.empty:
        # Position uses character-start ratio; bins are descriptive, not hypotheses.
        phrases = phrases.copy()
        phrases["position_bin"] = pd.cut(
            phrases["rel_pos"].astype(float),
            bins=[-0.000001, 1/3, 2/3, 1.000001], labels=["start", "middle", "end"],
            include_lowest=True,
        ).astype(str)
        phrases["span_word_length_bin"] = phrases["n_words"].map(
            lambda n: str(int(n)) if int(n) <= 4 else "5+"
        )
    else:
        phrases = phrases.assign(position_bin=pd.Series(dtype=str),
                                 span_word_length_bin=pd.Series(dtype=str))
    position = grouped(phrases, ["lang", "position_bin"], "span_position_distribution.csv")
    spanlength = grouped(phrases, ["lang", "span_word_length_bin"], "span_length_distribution.csv")

    word_metrics = word_tokens.groupby("query_id").agg(
        n_word_tokens=("token_index", "size"),
        n_content_tokens=("lexical_class", lambda s: int((s == "content_word").sum())),
        n_function_tokens=("lexical_class", lambda s: int((s == "function_word").sum())),
    ).reset_index()
    entity_counts = phrases[phrases.span_type.eq("named_entity")].groupby("query_id").size().rename("n_entities").reset_index()
    phrase_counts = phrases.groupby("query_id").size().rename("n_phrase_candidates").reset_index()
    query_df = selected[["query_id", "seed_id", "qid_source", "lang", "text"]].copy()
    query_df["n_chars"] = query_df.text.str.len()
    query_df["unicode_nfc_ok"] = query_df.text.map(lambda s: unicodedata.normalize("NFC", s) == s)
    query_df["has_repeated_whitespace"] = query_df.text.map(lambda s: bool(re.search(r"\s{2,}", s)))
    for extra in [word_metrics,entity_counts,phrase_counts]:
        query_df = query_df.merge(extra, on="query_id", how="left", validate="one_to_one")
    for col in ["n_word_tokens", "n_content_tokens", "n_function_tokens", "n_entities", "n_phrase_candidates"]:
        query_df[col] = query_df[col].fillna(0).astype(int)
    query_df.to_csv(out / "query_level_features.csv", index=False, encoding="utf-8-sig")

    querylen = query_df.groupby("lang").agg(
        n_queries=("query_id", "size"),
        mean_word_tokens=("n_word_tokens", "mean"),
        median_word_tokens=("n_word_tokens", "median"),
        mean_query_chars=("n_chars", "mean"),
        mean_entities=("n_entities", "mean"),
    ).reset_index()
    querylen.to_csv(out / "query_length_summary.csv", index=False, encoding="utf-8-sig")
    lengths = query_df.pivot(index="seed_id", columns="lang", values="n_word_tokens")
    length_pairs = lengths.dropna(subset=["en", "de"]).reset_index().rename(
        columns={"en": "n_words_en", "de": "n_words_de"})
    length_pairs["delta_words_de_minus_en"] = length_pairs["n_words_de"] - length_pairs["n_words_en"]
    length_pairs.to_csv(out / "pair_length_comparison.csv", index=False, encoding="utf-8-sig")

    examples = []
    for lang in ("en", "de"):
        for kind in ("named_entity", "noun_phrase", "verb_phrase", "content_word", "function_word"):
            subset = phrases[phrases.lang.eq(lang) & phrases.span_type.eq(kind)]
            examples.extend(subset.sort_values(["seed_id", "char_start"]).head(5).to_dict("records"))
    pd.DataFrame(examples, columns=list(phrases.columns)).to_csv(
        out / "sample_linguistic_analysis.csv", index=False, encoding="utf-8-sig")

    # Review template: aligned EN-DE spans are prioritized; otherwise review single spans only.
    if not align.empty:
        review = align.copy().sort_values("source_phrase_id", key=lambda x: x.map(
            lambda sid: hashlib.sha256(f"review:{sid}".encode()).hexdigest()
        )).head(review_n).copy()
        review["review_scope"] = "translation_alignment_candidate"
    else:
        original_cols = ["seed_id", "query_id", "lang", "phrase_id", "span_text", "span_type", "char_start", "char_end"]
        group_n = max(1, (review_n + 9) // 10)
        review = phrases.sort_values(["seed_id", "char_start"]).groupby(
            ["lang", "span_type"], sort=True, group_keys=False
        ).head(group_n)[original_cols].head(review_n).copy()
        review["review_scope"] = "monolingual_span_candidate"
    for field in ("review_decision", "meaning_preserved", "naturalness", "relevance_preserved", "reviewer_note"):
        review[field] = ""
    review.to_csv(out / "manual_review_template.csv", index=False, encoding="utf-8-sig")

    overview = {
        "n_seeds": int(selected.seed_id.nunique()),
        "n_queries": int(len(selected)),
        "n_word_tokens": int(len(word_tokens)),
        "n_phrase_candidates": int(len(phrases)),
        "n_named_entity_spans": int((phrases.span_type == "named_entity").sum()),
        "n_alignment_candidates_unverified": int(len(align)),
        "n_non_NFC_queries": int((~query_df.unicode_nfc_ok).sum()),
        "n_queries_repeated_whitespace": int(query_df.has_repeated_whitespace.sum()),
        "n_negative_or_invalid_offsets": 0,
    }
    pd.DataFrame([{"metric": k, "value": v} for k, v in overview.items()]).to_csv(
        out / "summary_overview.csv", index=False, encoding="utf-8-sig")

    # Default matplotlib palette; no hand-tuned colors. Each plot is an independent figure.
    def bar_chart(frame, key_col, filename, title, xlabel, ylabel="Count", top=15):
        if frame.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, "No observations", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
        else:
            piv = frame.pivot_table(index=key_col, columns="lang", values="count", aggfunc="sum", fill_value=0)
            order = piv.sum(axis=1).sort_values(ascending=False).head(top).index
            piv = piv.reindex(order)
            fig, ax = plt.subplots(figsize=(max(7, len(piv)*0.58), 4.8))
            piv.plot.bar(ax=ax)
            ax.set_ylabel(ylabel)
            ax.set_xlabel(xlabel)
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=35)
            ax.legend(title="Language")
        fig.tight_layout()
        fig.savefig(out/filename, dpi=170)
        plt.close(fig)

    bar_chart(pos, "pos", "fig_01_pos_distribution.png", "POS distribution by language", "Universal POS")
    bar_chart(lexical, "lexical_class", "fig_02_lexical_class.png", "Content vs function words", "Lexical class")
    bar_chart(ptypes, "span_type", "fig_03_phrase_types.png", "Extracted span candidates by type", "Span type")
    bar_chart(position, "position_bin", "fig_04_span_position.png", "Candidate span position", "Position bin")
    bar_chart(spanlength, "span_word_length_bin", "fig_05_span_length.png", "Candidate span length", "Word tokens")
    bar_chart(ner, "entity_label", "fig_06_ner_distribution.png", "Recognized entity labels", "NER label")

    if not pos_rate.empty:
        fig, ax = plt.subplots(figsize=(9, 4.7))
        pos_rate.pivot(index="pos", columns="lang", values="percentage").fillna(0).plot.bar(ax=ax)
        ax.set_title("POS share within each language")
        ax.set_ylabel("Percentage of analyzed word tokens")
        ax.set_xlabel("Universal POS")
        ax.tick_params(axis="x", rotation=40)
        fig.tight_layout()
        fig.savefig(out / "fig_08_pos_percentage.png", dpi=170)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for lang in ("en", "de"):
        arr = query_df.loc[query_df.lang.eq(lang), "n_word_tokens"].to_numpy()
        if len(arr):
            bins = np.arange(0, min(max(arr) + 2, 45), 1)
            ax.hist(arr, bins=bins, alpha=0.5, label=lang)
    ax.set_title("Query lengths in word tokens")
    ax.set_xlabel("Non-punctuation word tokens")
    ax.set_ylabel("Number of queries")
    ax.legend(title="Language")
    fig.tight_layout()
    fig.savefig(out/"fig_07_query_length_hist.png", dpi=170)
    plt.close(fig)
    return overview


def run_summary(selected: pd.DataFrame, full_data: pd.DataFrame, tokens: pd.DataFrame,
                phrases: pd.DataFrame, align: pd.DataFrame, output_dir: Path, args, model_meta):
    """A factual machine-readable audit, deliberately not a written analysis report."""
    stats = _save_tables_and_figures(selected, tokens, phrases, align, output_dir, args.review_n)
    stats.update({
        "input_n_queries": int(len(full_data)),
        "input_n_complete_en_de_pairs": int((full_data.groupby("seed_id")["lang"].nunique() == 2).sum()),
        "sample_seeds_requested": int(args.sample_seeds),
        "seed": int(args.seed),
        "alignment_seeds_requested": int(args.alignment_seeds),
        "offset_check": "PASS",
        "spacy_models": model_meta,
        "note": "All linguistic labels are automatic; alignments are unverified; H04 performs semantic validation.",
    })
    (output_dir / "h03_quality.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats

def main(argv=None):
    p=argparse.ArgumentParser(description='H03 EN/DE POS, NER, phrase analysis + optional SimAlign')
    p.add_argument('--queries', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, default=Path('H03_outputs'))
    p.add_argument('--sample-seeds', type=int, default=200, help='Number of EN-DE pairs; 0 means all pairs')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--alignment-seeds', type=int, default=0, help='0 disables SimAlign; e.g. 20 for optional demonstration')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-phrase-tokens', type=int, default=5)
    p.add_argument('--review-n', type=int, default=40, help='Number of human review candidates')
    p.add_argument('--tr01-phrase-table', type=Path, default=None)
    a=p.parse_args(argv)
    if a.sample_seeds<0 or a.alignment_seeds<0 or a.review_n<1:
        p.error('sample-seeds/alignment-seeds must be >=0; review-n >=1')
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    make_schema(out)
    all_data=load_queries(a.queries)
    preferred=[]
    if a.tr01_phrase_table:
        table=pd.read_csv(a.tr01_phrase_table)
        if 'qid' in table.columns:
            preferred=['s'+str(x) for x in table.qid.dropna().unique()]
        # Reference only, separate from output. Do not represent as auto NER/semantic labels.
        table.to_csv(out/'tr01_phrase_reference.csv',index=False,encoding='utf-8-sig')
    selected=select_queries(all_data,a.sample_seeds,a.seed,preferred)
    selected.to_csv(out/'analyzed_queries.csv',index=False,encoding='utf-8-sig')
    try:import spacy
    except ImportError as e:raise RuntimeError('Cần cài spaCy >=3.8 trước khi chạy') from e
    try:
        nlp_en=spacy.load('en_core_web_sm')
        nlp_de=spacy.load('de_core_news_sm')
    except OSError as e:
        raise RuntimeError('Thiếu spaCy models. Chạy: python -m spacy download en_core_web_sm; python -m spacy download de_core_news_sm') from e
    for name,nlp in [('en',nlp_en),('de',nlp_de)]:
        if not {'tagger','parser','ner'}.intersection(set(nlp.pipe_names)) or 'ner' not in nlp.pipe_names:
            raise RuntimeError(f'{name} pipeline thiếu thành phần học POS/NER: {nlp.pipe_names}')
    token_all=[];phrase_all=[]
    for i,(row,doc) in enumerate(_iter_docs(selected,nlp_en,nlp_de,a.batch_size),1):
        token_all.extend(token_rows(doc,row))
        phrase_all.extend(_span_phrases(doc,row,a.max_phrase_tokens))
        if i % 500 == 0 or i == len(selected):
            print(f'[H03 full] {i:,}/{len(selected):,} queries processed', flush=True)
    tokens=pd.DataFrame(token_all)
    phrases=pd.DataFrame(phrase_all)
    _check_offsets(tokens,phrases,selected.set_index('query_id').text.to_dict())
    tokens.to_csv(out/'token_annotations.csv',index=False,encoding='utf-8-sig')
    phrases.to_csv(out/'phrase_candidates.csv',index=False,encoding='utf-8-sig')
    align=auto_word_alignments(selected,phrases,nlp_en,nlp_de,a.alignment_seeds,a.seed)
    align.to_csv(out/'alignment_candidates.csv',index=False,encoding='utf-8-sig')
    aud=run_summary(selected,all_data,tokens,phrases,align,out,a,
        {"en": nlp_en.meta.get("version"), "de": nlp_de.meta.get("version")})
    (out/'environment.json').write_text(json.dumps({'python':platform.python_version(), 'spacy':spacy.__version__,
          'en_pipeline':nlp_en.meta.get('version'),'de_pipeline':nlp_de.meta.get('version'),
          'selected_n_seeds':a.sample_seeds, 'align_n_seeds':a.alignment_seeds},indent=2),encoding='utf8')
    print('H03 extraction complete:',json.dumps(aud,ensure_ascii=False))
    print('Results:',out.resolve())

if __name__=='__main__':main()
