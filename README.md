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
