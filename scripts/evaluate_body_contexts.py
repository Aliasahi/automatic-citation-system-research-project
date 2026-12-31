"""Evaluate models using extracted body citation contexts."""

from pathlib import Path
import re
import argparse
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CONTEXTS = ROOT / "body_citation_contexts.csv"
TOKEN_RE = re.compile(r"[a-z0-9]+")
MIN_SHARED_WORDS = 3
K = 5
MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "query_embeddings_minilm.pkl"),
    "specter": ("allenai/specter", "query_embeddings_specter.pkl"),
}
CANDIDATE_EMBEDDINGS = {
    "ACL": {
        "minilm": "paper_embeddings.pkl",
        "specter": "paper_embeddings_specter.pkl",
    },
    "CS": {
        "minilm": "arxiv_embeddings_minilm.pkl",
        "specter": "arxiv_embeddings_specter.pkl",
    },
}


def words(text):
    return {t for t in TOKEN_RE.findall(str(text).lower()) if t not in ENGLISH_STOP_WORDS and len(t) > 1}


def normalize(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("Embedding matrix contains non-finite values")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


def ci(values, seed=42):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(5000, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, .025)), float(np.quantile(samples, .975))


def f1_for_queries(labels, scores, threshold, query_indices, source_indices):
    per_query = []
    query_counts = []
    totals = np.zeros(4, dtype=np.int64)  # TP, FP, TN, FN
    for q in query_indices:
        mask = np.ones(scores.shape[1], dtype=bool)
        if source_indices[q] >= 0:
            mask[source_indices[q]] = False
        y = labels[q, mask]
        pred = scores[q, mask] >= threshold
        tp = int(np.sum(y & pred)); fp = int(np.sum(~y & pred))
        tn = int(np.sum(~y & ~pred)); fn = int(np.sum(y & ~pred))
        totals += (tp, fp, tn, fn)
        query_counts.append((tp, fp, tn, fn))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per_query.append(2 * p * r / (p + r) if p + r else 0.0)
    tp, fp, tn, fn = totals
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return f1, totals, np.asarray(per_query), np.asarray(query_counts)


def f1_ci_from_query_counts(query_counts, seed=42):
    query_counts = np.asarray(query_counts, dtype=np.int64)
    if not len(query_counts):
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    sampled = query_counts[
        rng.integers(0, len(query_counts), size=(5000, len(query_counts)))
    ].sum(axis=1)
    tp, fp, _, fn = sampled.T
    f1_values = np.divide(
        2 * tp,
        2 * tp + fp + fn,
        out=np.zeros(len(sampled), dtype=float),
        where=(2 * tp + fp + fn) != 0,
    )
    return float(np.quantile(f1_values, .025)), float(np.quantile(f1_values, .975))


def evaluate(corpus, model_name, contexts, df, candidate_embeddings, unique_contexts=False):
    subset = contexts[contexts.corpus == corpus].sort_values("query_index").reset_index(drop=True)
    if unique_contexts:
        subset["source_query_indexes"] = subset.groupby(
            ["url", "context"], sort=False
        )["query_index"].transform(lambda values: "|||".join(map(str, values)))
        subset["duplicate_query_records"] = subset.groupby(
            ["url", "context"], sort=False
        )["query_index"].transform("size")
        subset = subset.drop_duplicates(["url", "context"], keep="first").reset_index(drop=True)
    text = subset.context.fillna("").tolist()
    encoder_name, query_out = MODELS[model_name]
    if unique_contexts:
        query_out = f"query_embeddings_{corpus.lower()}_{model_name}_unique.pkl"
    encoder = SentenceTransformer(encoder_name, local_files_only=True)
    query_embeddings = normalize(encoder.encode(text, show_progress_bar=False, convert_to_numpy=True))
    joblib.dump({"query_metadata": subset, "embeddings": query_embeddings}, DATA / query_out)
    scores = query_embeddings @ normalize(candidate_embeddings).T
    if not np.isfinite(scores).all():
        raise ValueError("Similarity matrix contains non-finite values")
    candidate_text = df.abstract.fillna("").astype(str).tolist()
    candidate_words = [words(t) for t in candidate_text]
    labels = np.zeros((len(subset), len(df)), dtype=bool)
    for q, context in enumerate(text):
        qwords = words(context)
        for c, cwords in enumerate(candidate_words):
            labels[q, c] = len(qwords & cwords) >= MIN_SHARED_WORDS
    source_indices = []
    for _, row in subset.iterrows():
        matches = np.flatnonzero(df.url.fillna("").astype(str).to_numpy() == str(row.url))
        if len(matches) != 1:
            raise ValueError(
                f"Expected one candidate URL match for source {row.url!r}; "
                f"found {len(matches)}"
            )
        source_indices.append(int(matches[0]))
    source_indices = np.asarray(source_indices)
    split = max(1, int(len(subset) * .7))
    calibration = np.arange(split); test = np.arange(split, len(subset))
    calibration_scores = []
    for q in calibration:
        mask = np.ones(scores.shape[1], dtype=bool)
        mask[source_indices[q]] = False
        calibration_scores.extend(scores[q, mask])
    candidates = np.unique(calibration_scores)
    best = (-1.0, 0.0)
    for threshold in candidates[::max(1, len(candidates) // 100)]:
        f1, _, _, _ = f1_for_queries(labels, scores, threshold, calibration, source_indices)
        if f1 > best[0]: best = (f1, float(threshold))
    test_f1, totals, _, test_query_counts = f1_for_queries(
        labels, scores, best[1], test, source_indices
    )
    pvals=[]; rvals=[]; rrvals=[]; audit=[]
    for q in range(len(subset)):
        mask=np.ones(len(df),dtype=bool)
        if source_indices[q] >= 0: mask[source_indices[q]]=False
        order=np.flatnonzero(mask)[np.argsort(scores[q,mask])[::-1]]
        top=order[:K]; top_rel=int(labels[q,top].sum()); total_rel=int(labels[q,order].sum())
        pvals.append(top_rel/K); rvals.append(top_rel/total_rel if total_rel else 0.0)
        rr=0.0
        for rank, idx in enumerate(order,1):
            if labels[q,idx]: rr=1.0/rank; break
        rrvals.append(rr)
        rank_map={int(idx):rank for rank,idx in enumerate(order,1)}
        for c in np.flatnonzero(mask):
            audit.append({"corpus":corpus,"model":model_name.upper(),"query_index":int(subset.loc[q,"query_index"]),"query_id":str(subset.loc[q,"url"]),"candidate_index":int(c),"candidate_id":str(df.iloc[c].get("url","")),"label_relevant":int(labels[q,c]),"similarity_score":float(scores[q,c]),"rank":rank_map[int(c)],"split":"calibration" if q<split else "test","self_match_excluded":True})
    suffix = "_unique" if unique_contexts else ""
    audit_path = ROOT / f"audit_body_scores_{corpus.lower()}_{model_name}{suffix}.csv"
    pd.DataFrame(audit).to_csv(audit_path, index=False)
    return {
        "corpus": corpus,
        "model": model_name.upper(),
        "queries": len(subset),
        "excluded": int((contexts.corpus == corpus).sum()) - len(subset),
        "avg_relevant": float(
            np.mean(
                [
                    labels[q].sum() - int(labels[q, source_indices[q]])
                    for q in range(len(subset))
                ]
            )
        ),
        "precision": float(np.mean(pvals)),
        "recall": float(np.mean(rvals)),
        "mrr": float(np.mean(rrvals)),
        "threshold": best[1],
        "f1": test_f1,
        "tp": int(totals[0]),
        "fp": int(totals[1]),
        "tn": int(totals[2]),
        "fn": int(totals[3]),
        "p_ci": ci(pvals),
        "r_ci": ci(rvals),
        "mrr_ci": ci(rrvals),
        "f1_ci": f1_ci_from_query_counts(test_query_counts),
        "audit_path": str(audit_path),
        "query_path": str(DATA / query_out),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=["ACL", "CS", "both"], default="both")
    parser.add_argument("--model", choices=["minilm", "specter", "both"], default="both")
    parser.add_argument("--unique-contexts", action="store_true")
    args = parser.parse_args()
    contexts=pd.read_csv(CONTEXTS,dtype={"query_index":int})
    out=[]
    corpora = ["ACL", "CS"] if args.corpus == "both" else [args.corpus]
    model_names = list(MODELS) if args.model == "both" else [args.model]
    for corpus in corpora:
        for model_name in model_names:
            embed_file = CANDIDATE_EMBEDDINGS[corpus][model_name]
            bundle=joblib.load(DATA/embed_file); df=bundle["data"].reset_index(drop=True)
            out.append(
                evaluate(
                    corpus,
                    model_name,
                    contexts,
                    df,
                    bundle["embeddings"],
                    unique_contexts=args.unique_contexts,
                )
            )
    suffix = "all" if args.corpus == "both" and args.model == "both" else f"{args.corpus.lower()}_{args.model}"
    if args.unique_contexts:
        suffix += "_unique"
    pd.DataFrame(out).to_json(ROOT/f"body_evaluation_results_{suffix}.json",orient="records",indent=2)
    with (ROOT/f"body_evaluation_results_{suffix}.txt").open("w") as h:
        h.write("Evaluation using extracted body citation contexts; source-paper self-match excluded.\n")
        h.write("Thresholds calibrated on 70% of valid queries; all reported F1/confusion counts use the remaining 30% test queries.\n\n")
        for r in out:
            h.write(f"{r['corpus']} {r['model']}: queries={r['queries']}, P@5={r['precision']:.4f} [{r['p_ci'][0]:.4f},{r['p_ci'][1]:.4f}], R@5={r['recall']:.4f} [{r['r_ci'][0]:.4f},{r['r_ci'][1]:.4f}], MRR={r['mrr']:.4f} [{r['mrr_ci'][0]:.4f},{r['mrr_ci'][1]:.4f}], F1={r['f1']:.4f} [{r['f1_ci'][0]:.4f},{r['f1_ci'][1]:.4f}], TP={r['tp']}, FP={r['fp']}, TN={r['tn']}, FN={r['fn']}, threshold={r['threshold']:.6f}\n")
            h.write(f"Audit: {r['audit_path']}\nQueries: {r['query_path']}\n\n")
        h.write("The three unavailable/unrecoverable papers were excluded; no abstract substitution was used.\n")


if __name__ == "__main__": main()
