# Automatic Citation System Research Audit

## Current submission package

The final supplementary audit is available in [release v1.1.0](https://github.com/Aliasahi/automatic-citation-system-research-project/releases/tag/v1.1.0). It includes the final per-pair score, heuristic label, rank, split, and source-exclusion files; the GROBID marker audit; pinned candidate/context tables and checksums; and evaluation scripts.

The ACL source table has 500 records, including 268 repeated exact URL/context rows; the final ACL metrics use 232 unique query pairs. The CS evaluation uses 497 valid contexts. The primary labels remain a three-shared-content-word heuristic, not verified citation suitability. GROBID 0.9.1 verified none of 1,832 distinct non-source ACL recorded pairs, found one additional ACL candidate-pool link outside those IDs, and verified no CS candidate-pool link.

The archived candidate lists are pinned by URLs and SHA-256 checksums. The original ACL selection procedure, formal upstream snapshot identifiers, and historical per-PDF download dates were not preserved and are not inferred. See `SUBMISSION_REPRODUCIBILITY_README.md` in the release archive for the exact protocol and remaining provenance limits. Release v1.1.0 supersedes the earlier v1.0.0 audit assets.
