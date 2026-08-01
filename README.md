# Revisiting Graph Representations for ML-Based BCSD

This repository is the source-code release for:

> Tengteng Yang, Yikun Hu, Jican Zhang, Lei Xue, Ming Fan, and Liang Zhang.  
> **Revisiting Graph Representations for ML-Based Binary Code Similarity**  
> **Detection: A Systematic Study.** Proceedings of the ACM on Software  
> Engineering (ISSTA 2026). DOI: [10.1145/3832258](https://doi.org/10.1145/3832258).

The camera-ready PDF is included in this repository.

## Availability

This Git repository contains the core implementation, configurations, and a
small amount of inspectable metadata. Large experimental result files are
**not** stored here.

**A packaged copy of the code and the experimental results will be uploaded to
Google Drive. The download link and checksums will be added here when the
upload is available.**

Large runtime artifacts—including binaries, IDA/Ghidra databases, processed
graph inputs, checkpoints, embeddings, and pickle files—are not tracked in
Git. Treat the Google Drive package as a separate release and verify it
against the checksums that will accompany it.

## Repository contents

| Area                 | Included content                                                                                                   |
| -------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Binary lifting       | IDA Pro and Ghidra helper source in [`BinaryAnalysis/`](BinaryAnalysis/)                                           |
| Graph preprocessing  | Representation-specific encoders in [`Preprocess/`](Preprocess/)                                                   |
| Learning             | Structure2Vec, GGNN, GIN, and SGFormer implementations plus 4 × 13 training configurations in [`Models/`](Models/) |
| Postprocessing       | Dataset generation, evaluation, retrieval, and plotting source in [`Postprocess/`](Postprocess/)                   |
| Small metadata       | Dataset-3 CVE metadata and the RQ3 TP/FN/FP pair selections                                                        |
| Experimental results | Not included in Git; planned for the Google Drive release                                                          |

The study compares A-CFG, M-CFG, P-CFG, P-DFG, P-DDSG, M-LSFG,
P-PDG, A-BDG, and P-SOG across four learning backbones. The paper protocol
uses Python 3.10, PyTorch Geometric 2.6.1, a batch size of 80, learning rate
of 0.001, margin 0.1, at most 50 epochs, and ten training executions.

## Environment

```bash
conda env create -f environment.yml
conda activate ml-bcsd
```

The BDG preprocessor has additional requirements in
[`environment-bdg.yml`](environment-bdg.yml). Binary lifting also requires
IDA Pro and/or Ghidra; proprietary tools are not redistributed here.

Use separate roots for code, data, and generated results:

```bash
export MLBCSD_CODE_ROOT=/path/to/empirical_graphs_used_in_ML-BCSD
export MLBCSD_DATA_ROOT=/path/to/mlbcsd-data
export MLBCSD_RESULTS_ROOT=/path/to/mlbcsd-results
```

Expected data layout under `MLBCSD_DATA_ROOT` (or the corresponding
repository mount points):

- `Binaries/Dataset-{1,2,3}/` — binaries (external)
- `IDBs/Dataset-{1,2,3}/` — IDA databases (external)
- `GDBs/Dataset-{1,2,3}/` — Ghidra databases (external)
- `DBs/` — processed graph databases / pickles (external; small Dataset-3
  metadata is kept in Git)
- `Inputs/` — training / testing pair lists (external; RQ3 explain CSVs are
  kept in Git)

Load pickle files only from a trusted artifact source.

## Train one configuration

The following command requests ten fresh executions, matching the repeat count
reported in the paper:

```bash
cd Models
python main.py \
  --train \
  --dataset one \
  --cfg cfgs/train/ggnn/sog_opcxxx_ggnn.json \
  --inputdir "$MLBCSD_DATA_ROOT/DBs/Dataset-1_common_pkl_filtered" \
  --outputdir "$MLBCSD_RESULTS_ROOT/EXPs/sog-opcxxx/ggnn" \
  --repeats 10
```

`--repeats 10` controls only the number of indexed executions. It does not
recover the unpublished run identities or seeds behind the paper's final
tables. Validation, testing, Dataset-2/3 inference, and explanation entry
points live under the corresponding source directories.

## Included metadata

`DBs/Dataset-3/matched.json` contains 625 CVE metadata entries and 3,927
unique vulnerable-function instances. After deduplication and removal of
groups with fewer than two variants, 564 CVEs remain evaluable, matching the
paper protocol. The repository also retains the 300 TP, 90 FN, and 90 FP pair
selection CSVs under `Inputs/explain/`.

These small files are insufficient for an end-to-end rerun by themselves; the
corresponding databases, graph inputs, checkpoints, and result files remain
external.

## Citation and license

Please cite the paper using DOI
[10.1145/3832258](https://doi.org/10.1145/3832258). A machine-readable
citation record is provided in [`CITATION.cff`](CITATION.cff).

This repository is released under the [MIT License](LICENSE). Third-party
attributions for adapted upstream code are listed in [`NOTICE`](NOTICE).
