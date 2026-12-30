# Automatic Citation System Research Audit

This public repository contains the corpus manifests, context extracts, per-pair audit files, consistency checks, reproduction scripts, and snapshot metadata for the manuscript “Toward Resource-Aware Citation Recommendation: Retrieval Effectiveness, Threshold Sensitivity, and Computational Efficiency of MiniLM and SPECTER.”

## Repository and release

- Repository: https://github.com/Aliasahi/automatic-citation-system-research-project
- Audit release: https://github.com/Aliasahi/automatic-citation-system-research-project/releases/tag/v1.0.0

The repository contains the corpus/context CSVs and smaller audit files. The public release contains the two large ACL per-pair audit CSVs.

## Relevance boundary

The primary labels are a keyword-overlap heuristic. They do not establish expert-validated or verified citation suitability. Recorded ACL cited-paper IDs and sparse CS OpenAlex references are audit or provenance data only.

## Reproducibility boundary

The repository pins the available corpus/context files by URL and SHA-256 metadata in `snapshot_metadata.json`. It does not infer or claim formal ACL corpus snapshot identities or original historical PDF download dates that were not preserved.

## Available files

- `corpus/` — candidate, context, ground-truth, and download-manifest CSVs
- `audit/` — per-pair rankings, labels, scores, splits, consistency checks, and coverage audits
- `scripts/` — body-context extraction, preparation, and evaluation scripts
- `snapshot_metadata.json` — machine-readable sample and provenance metadata
- `reproducibility_manifest.csv` — SHA-256 manifest

## Protocol summary

- 1,000 ACL candidate papers
- 500 ACL source contexts
- 500 arXiv candidate papers
- 497 valid CS contexts
- Candidate text: title plus abstract
- Relevance heuristic: at least three shared content words
- Ranking cutoff: K=5
- Source-paper exclusion: applied before ranking
- Threshold calibration: first 70% of valid queries
- Held-out reporting: remaining 30%
- Bootstrap seed: 42
