# Dataset-3 vulnerability metadata

`matched.json` is the fixed vulnerability metadata used by the camera-ready
RQ2 scripts. It contains 625 top-level CVE metadata entries and 3,927 unique
vulnerable-function instances.

- size: 966,448 bytes
- SHA-256: `3f2ea55abad06a55fd484827140d713c2638fdcb5c98b1df08458860f33366d9`

The JSON keeps relative references to the corresponding Dataset-3 IDA
databases. Do not edit or reformat it when reproducing the reported analysis.

The paper reports 564 evaluable CVEs. The apparent difference is intentional:
the search code deduplicates each `(CVE, vulnerable function)` group, skips
groups with fewer than two variants, and includes a CVE in the macro average
only when at least one eligible group remains. Applying that rule gives 858
eligible groups and exactly 564 CVEs. The filtering implementation is in
`Postprocess/2.summarize_results/vuln_search.py`.

`cve_data_export.csv` is a small CVE/project/vulnerable-function index copied
from the final server-side Dataset-3 metadata directory. It is descriptive;
`matched.json` remains the executable source for RQ2.
