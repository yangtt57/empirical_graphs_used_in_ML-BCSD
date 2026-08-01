# RQ3 pair selections

- `explain_pairs_300.csv`: 300 true-positive pairs used by the main retention
  analysis.
- `fn/explain_fn_pairs_90.csv`: 90 false-negative pairs used by the
  supplementary analysis.
- `fp/explain_fp_pairs_90.csv`: 90 false-positive pairs used by the
  supplementary analysis.

IDB paths in these tables are identifiers relative to the external data root.
Materialized graph pickle files are not tracked. If they are distributed in a
separate bundle, publish a SHA-256 manifest and load them only from a trusted
source.
