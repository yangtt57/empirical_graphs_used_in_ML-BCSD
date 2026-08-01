# BDG preprocessing environment

`gnn_preprocessing_bdg.py` is the only release script that uses
`sentence-transformers`. Its Jina embedding stack requires a newer PyTorch than
the paper's shared model environment, so run it separately:

```bash
conda env create -f environment-bdg.yml
conda activate ml-bcsd-bdg
python Preprocess/bdg/gnn_preprocessing_bdg.py --help
```

The script pins the author-side cached revision
`f1944de8402dcd5f2b03f822a4bc22a7f2de2eb9` of
`jinaai/jina-embeddings-v3` and loads its remote model code lazily. Override it
only for an explicitly versioned new dataset build:

```bash
export MLBCSD_BDG_EMBEDDING_MODEL=jinaai/jina-embeddings-v3
export MLBCSD_BDG_EMBEDDING_REVISION=<immutable-commit>
```

Because `trust_remote_code=True` executes third-party code, use only the pinned
revision from the official model repository and verify the downloaded snapshot.
The final data manifest must confirm which revision generated the distributed
BDG graph inputs.
