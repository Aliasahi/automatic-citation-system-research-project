# Automatic Citation System Research Project

This repository contains the reproducibility and audit package for the study “Toward Resource-Aware Citation Recommendation: Retrieval Effectiveness, Threshold Sensitivity, and Computational Efficiency of MiniLM and SPECTER.”

## Contents

- `audit/` — saved per-pair rankings, held-out splits, confusion-matrix inputs, OpenAlex coverage, and consistency checks
- `corpus/` — corpus, ground-truth, context, and download-manifest CSVs
- `scripts/` — context extraction, preparation, and body-context evaluation scripts
- `reproducibility_manifest.csv` — SHA-256 file manifest
- `reproducibility_metadata.json` — machine-readable sample and protocol metadata

## Relevance status

The primary ranking labels are a keyword-overlap heuristic. They do not establish expert-validated or verified citation suitability. Recorded ACL cited-paper IDs and sparse CS OpenAlex references are audit or provenance data, not validated relevance ground truth.

## Data scope

The package preserves 1,000 ACL candidate records, 500 ACL source contexts, 500 arXiv candidate records, and 497 valid CS contexts. Formal historical snapshot identifiers and original download dates are not inferred.

## Release assets

Large ACL per-pair audit CSVs are provided in the public release:

- https://github.com/Aliasahi/automatic-citation-system-research-project/releases/tag/v1.0.0

Repository commit associated with the initial package: `99adcf31e469970ae93321b271783befd411eb61`.

## Corpus snapshot metadata

The reproducible snapshot manifest is available at [`snapshot_metadata.json`](snapshot_metadata.json). It records the candidate/context file SHA-256 hashes, the 1,000 ACL and 500 arXiv candidate sets, the 997 valid contexts, the 998 existing PDF files, the 31 December 2026 metadata recheck date, and the public repository/release links.

Formal ACL collection snapshot IDs and original historical PDF download dates were not preserved and are not inferred.
