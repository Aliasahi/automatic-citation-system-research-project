"""Download source papers and extract two-sentence body citation contexts.

This script deliberately does not use abstracts as citation contexts. It removes
the abstract and reference-list portions of extracted PDF text, then selects a
two-sentence window containing a conventional author-year or numeric citation.
"""

from __future__ import annotations

import csv
import argparse
import logging
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PDF_ROOT = DATA / "fulltext_papers"
USER_AGENT = "citation-evaluation-research/1.0"
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")
CITATION_RE = re.compile(
    r"(?:\[[0-9][0-9,;\-\s]*\]|\([A-Z][A-Za-z'\-]+(?:\s+et\s+al\.)?,?\s+\d{4}[a-z]?\))"
)


def pdf_url(url: str) -> str:
    url = str(url).strip()
    if "arxiv.org/abs/" in url:
        return url.replace("/abs/", "/pdf/").rstrip("/") + ".pdf"
    return url.rstrip("/") + ".pdf"


def download(url: str, destination: Path) -> str:
    if destination.exists() and destination.stat().st_size > 10_000:
        return "cached"
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(pdf_url(url), headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=45) as response:
            payload = response.read()
        if not payload.startswith(b"%PDF"):
            return "not_pdf"
        destination.write_bytes(payload)
        return "downloaded"
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        return f"error:{type(exc).__name__}"


def extract_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    # Citation contexts are normally in the introduction/related-work body;
    # avoid spending minutes parsing references and appendices.
    return "\n".join(page.extract_text() or "" for page in reader.pages[:8])


def body_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    lower = text.lower()
    abstract_end = re.search(r"\b(?:1\s*\.?\s*introduction|introduction)\b", lower)
    if abstract_end:
        text = text[abstract_end.start():]
    references = re.search(r"\b(?:references|bibliography)\b", text, re.I)
    if references:
        text = text[:references.start()]
    return text


def context_from_body(text: str) -> tuple[str, str]:
    body = body_text(text)
    sentences = [s.strip() for s in SENTENCE_RE.split(body) if len(s.strip()) >= 35]
    for i, sentence in enumerate(sentences):
        if CITATION_RE.search(sentence):
            window = sentences[i : i + 2]
            if len(window) == 2:
                return " ".join(window), "citation_window"
            if i > 0:
                return " ".join(sentences[i - 1 : i + 1]), "citation_window"
    return "", "no_citation_window"


def source_rows() -> list[dict[str, str]]:
    acl = pd.read_csv(DATA / "papers_sample.csv")
    gt = pd.read_csv(DATA / "ground_truth.csv")
    acl_by_title = {str(row.title): row for row in acl.itertuples()}
    rows = []
    for row in gt.itertuples():
        paper = acl_by_title.get(str(row.source_paper_title))
        if paper is None:
            rows.append({"corpus": "ACL", "source_paper_id": str(row.source_paper_id), "title": str(row.source_paper_title), "url": "", "status": "title_not_found"})
        else:
            rows.append({"corpus": "ACL", "source_paper_id": str(row.source_paper_id), "title": str(paper.title), "url": str(paper.url), "status": "pending"})
    arxiv = pd.read_csv(DATA / "arxiv_papers.csv")
    for idx, row in arxiv.iterrows():
        rows.append({"corpus": "CS", "source_paper_id": str(row.get("url", idx)), "title": str(row.title), "url": str(row.url), "status": "pending"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    args = parser.parse_args()
    rows = source_rows()
    end = len(rows) if args.end is None else min(args.end, len(rows))
    selected = rows[args.start:end]
    manifest = ROOT / f"fulltext_download_manifest_{args.start}_{end}.csv"
    for local_index, row in enumerate(selected, start=args.start):
        if not row["url"]:
            continue
        path = PDF_ROOT / row["corpus"].lower() / f"{local_index:04d}.pdf"
        row["pdf_path"] = str(path)
        row["download_status"] = download(row["url"], path)
        if row["download_status"] in {"cached", "downloaded"}:
            try:
                context, method = context_from_body(extract_pdf_text(path))
                row["context"] = context
                row["context_method"] = method
            except Exception as exc:
                row["context"] = ""
                row["context_method"] = f"pdf_error:{type(exc).__name__}"
        else:
            row["context"] = ""
            row["context_method"] = "download_failed"
        if local_index % 10 == 0:
            print(local_index, row.get("download_status"), row.get("context_method"), flush=True)
        time.sleep(0.05)
    fields = sorted({key for row in rows for key in row})
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    print(f"Wrote {manifest}")


if __name__ == "__main__":
    main()
