"""Combine full-text batch manifests into the evaluation query table."""

from pathlib import Path
import re
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def body_text(path: Path) -> str:
    text = "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages[:8])
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    intro = re.search(r"\b(?:1\s*\.?\s*introduction|introduction)\b", text, re.I)
    if intro:
        text = text[intro.start():]
    refs = re.search(r"\b(?:references|bibliography)\b", text, re.I)
    return text[:refs.start()] if refs else text


def main():
    root = ROOT
    ranges = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 400),
              (400, 600), (600, 800), (800, 1000)]
    frames = [pd.read_csv(root / f"fulltext_download_manifest_{a}_{b}.csv", dtype=str)
              for a, b in ranges]
    df = pd.concat(frames, ignore_index=True)
    df["query_index"] = df["pdf_path"].fillna("").map(
        lambda value: int(Path(value).stem) if value else -1
    )
    df = df.sort_values("query_index").drop_duplicates("query_index", keep="last")
    fallback = 0
    for idx, row in df.iterrows():
        if row.get("context_method") != "no_citation_window":
            continue
        path = Path(str(row["pdf_path"]))
        if not path.exists():
            continue
        sentences = [s.strip() for s in SENTENCE_RE.split(body_text(path)) if len(s.strip()) >= 35]
        if len(sentences) >= 2:
            df.at[idx, "context"] = " ".join(sentences[:2])
            df.at[idx, "context_method"] = "body_window_without_detectable_citation"
            fallback += 1
    df = df[df["context"].fillna("").str.len() > 0].copy()
    df["context"] = df["context"].str.replace(r"\s+", " ", regex=True).str.strip()
    out = root / "body_citation_contexts.csv"
    df.to_csv(out, index=False)
    print(f"rows={len(df)} fallback_body_windows={fallback}")
    print(df.groupby(["corpus", "context_method"]).size().to_string())
    print(out)


if __name__ == "__main__":
    main()
