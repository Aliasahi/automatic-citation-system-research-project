"""Summarize explicitly selected per-pair body-context audit files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
BOOTSTRAP_REPLICATES = 5000
PAIR_COLUMNS = [
    "query_index",
    "candidate_index",
    "query_id",
    "candidate_id",
    "label_relevant",
]


def f1(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def mean_ci(values, seed):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = values[
        rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    ].mean(axis=1)
    return [
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    ]


def summarize(path):
    data = pd.read_csv(path)
    if data.empty:
        raise ValueError(f"Audit file is empty: {path}")
    if not data.self_match_excluded.astype(str).str.lower().eq("true").all():
        raise ValueError(f"Source-paper exclusion is not verified in {path}")
    if not np.isfinite(data.similarity_score.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite similarity score in {path}")

    corpus = str(data.corpus.iloc[0])
    model = str(data.model.iloc[0]).upper()
    queries = sorted(data.query_index.unique().tolist())
    split = max(1, int(len(queries) * 0.7))
    calibration, test = queries[:split], queries[split:]
    if set(data.loc[data.query_index.isin(calibration), "split"]) != {"calibration"}:
        raise ValueError(f"Calibration split does not match query order in {path}")
    if set(data.loc[data.query_index.isin(test), "split"]) != {"test"}:
        raise ValueError(f"Test split does not match query order in {path}")

    calibration_scores = data.loc[
        data.query_index.isin(calibration), "similarity_score"
    ].to_numpy()
    candidates = np.unique(calibration_scores)
    best = (-1.0, 0.0)
    for threshold in candidates[:: max(1, len(candidates) // 100)]:
        selected = data[data.query_index.isin(calibration)]
        predictions = selected.similarity_score.to_numpy() >= threshold
        labels = selected.label_relevant.to_numpy(dtype=bool)
        tp = int(np.sum(labels & predictions))
        fp = int(np.sum(~labels & predictions))
        fn = int(np.sum(labels & ~predictions))
        score = f1(tp, fp, fn)
        if score > best[0]:
            best = (score, float(threshold))
    threshold = best[1]

    precision, recall, reciprocal_rank, top5_scores = [], [], [], []
    test_counts = []
    for query in queries:
        group = data[data.query_index == query].sort_values("rank")
        top5 = group.head(5)
        relevant_in_top5 = int(top5.label_relevant.sum())
        total_relevant = int(group.label_relevant.sum())
        precision.append(relevant_in_top5 / 5)
        recall.append(
            relevant_in_top5 / total_relevant if total_relevant else 0.0
        )
        relevant_ranks = group.loc[
            group.label_relevant.astype(bool), "rank"
        ]
        reciprocal_rank.append(
            1 / float(relevant_ranks.iloc[0]) if len(relevant_ranks) else 0.0
        )
        top5_scores.append(float(top5.similarity_score.mean()))
        if query in test:
            labels = group.label_relevant.to_numpy(dtype=bool)
            predictions = group.similarity_score.to_numpy() >= threshold
            test_counts.append(
                (
                    int(np.sum(labels & predictions)),
                    int(np.sum(~labels & predictions)),
                    int(np.sum(~labels & ~predictions)),
                    int(np.sum(labels & ~predictions)),
                )
            )

    counts = np.asarray(test_counts, dtype=np.int64)
    tp, fp, tn, fn = map(int, counts.sum(axis=0))
    rng = np.random.default_rng(SEED)
    sampled_counts = counts[
        rng.integers(
            0,
            len(counts),
            size=(BOOTSTRAP_REPLICATES, len(counts)),
        )
    ].sum(axis=1)
    denominators = 2 * sampled_counts[:, 0] + sampled_counts[:, 1] + sampled_counts[:, 3]
    f1_samples = np.divide(
        2 * sampled_counts[:, 0],
        denominators,
        out=np.zeros(BOOTSTRAP_REPLICATES, dtype=float),
        where=denominators != 0,
    )

    per_query_candidates = data.groupby("query_index").size()
    if per_query_candidates.nunique() != 1:
        raise ValueError(f"Unequal candidate counts by query in {path}")
    return {
        "corpus": corpus,
        "model": model,
        "queries": len(queries),
        "calibration_queries": len(calibration),
        "test_queries": len(test),
        "query_candidate_pairs": int(len(data)),
        "candidates_per_query": int(per_query_candidates.iloc[0]),
        "precision": float(np.mean(precision)),
        "recall": float(np.mean(recall)),
        "mrr": float(np.mean(reciprocal_rank)),
        "avg_top5_cosine": float(np.mean(top5_scores)),
        "f1": f1(tp, fp, fn),
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "p_ci": mean_ci(precision, SEED),
        "r_ci": mean_ci(recall, SEED + 1),
        "mrr_ci": mean_ci(reciprocal_rank, SEED + 2),
        "f1_ci": [
            float(np.quantile(f1_samples, 0.025)),
            float(np.quantile(f1_samples, 0.975)),
        ],
        "score_min": float(data.similarity_score.min()),
        "score_max": float(data.similarity_score.max()),
        "audit_path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
    }, data


def paired_differences(minilm, specter, corpus):
    left = minilm[PAIR_COLUMNS].sort_values(PAIR_COLUMNS[:2]).reset_index(drop=True)
    right = specter[PAIR_COLUMNS].sort_values(PAIR_COLUMNS[:2]).reset_index(drop=True)
    if not left.equals(right):
        raise ValueError(f"{corpus} model audits do not share identical labeled pairs")

    def query_metrics(data):
        metrics = {}
        for query, group in data.groupby("query_index", sort=True):
            group = group.sort_values("rank")
            top5 = group.head(5)
            relevant_in_top5 = int(top5.label_relevant.sum())
            total_relevant = int(group.label_relevant.sum())
            relevant_ranks = group.loc[
                group.label_relevant.astype(bool), "rank"
            ]
            metrics[int(query)] = {
                "precision": relevant_in_top5 / 5,
                "recall": (
                    relevant_in_top5 / total_relevant if total_relevant else 0.0
                ),
                "mrr": (
                    1 / float(relevant_ranks.iloc[0])
                    if len(relevant_ranks)
                    else 0.0
                ),
            }
        return metrics

    left_metrics = query_metrics(minilm)
    right_metrics = query_metrics(specter)
    if left_metrics.keys() != right_metrics.keys():
        raise ValueError(f"{corpus} model audits do not share identical queries")

    result = {}
    for metric in ("precision", "recall", "mrr"):
        differences = np.asarray(
            [
                left_metrics[query][metric] - right_metrics[query][metric]
                for query in left_metrics
            ]
        )
        rng = np.random.default_rng(SEED)
        samples = differences[
            rng.integers(
                0,
                len(differences),
                size=(BOOTSTRAP_REPLICATES, len(differences)),
            )
        ].mean(axis=1)
        result[metric] = {
            "difference_minilm_minus_specter": float(differences.mean()),
            "ci95": [
                float(np.quantile(samples, 0.025)),
                float(np.quantile(samples, 0.975)),
            ],
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--files",
        nargs="+",
        required=True,
        help="Explicit per-pair audit CSVs; do not include stale runs.",
    )
    parser.add_argument("--output", default="body_evaluation_results_final.json")
    args = parser.parse_args()

    results, frames = [], {}
    for file in args.files:
        path = Path(file)
        if not path.is_absolute():
            path = ROOT / path
        result, frame = summarize(path)
        key = (result["corpus"], result["model"])
        if key in frames:
            raise ValueError(f"Duplicate corpus/model audit: {key}")
        results.append(result)
        frames[key] = frame

    paired = {}
    for corpus in sorted({corpus for corpus, _ in frames}):
        if (corpus, "MINILM") in frames and (corpus, "SPECTER") in frames:
            paired[corpus] = paired_differences(
                frames[(corpus, "MINILM")],
                frames[(corpus, "SPECTER")],
                corpus,
            )

    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    summary = {
        "bootstrap": {
            "method": "query-level bootstrap with replacement",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": SEED,
        },
        "results": results,
        "paired_differences": paired,
    }
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
