# Empirical Graphs Used in ML-BCSD

This repository contains the code and the dataset for our paper: "Revisiting Graph Representations for ML-Based Binary Code Similarity Detection: A Systematic Study" (PACMSE 3(ISSTA), Article ISSTA167, DOI: [10.1145/3832258](https://doi.org/10.1145/3832258)).

## Additional technical information

The technical report, with additional information on the dataset, the selected graphs, and additional tables, is available at `Supplementary_Material.pdf`.

## Artifacts

Description of folders:

- [BinaryAnalysis](/BinaryAnalysis/): contains helper scripts ([ghidra](/BinaryAnalysis/ghidra/), [ida-microcode](/BinaryAnalysis/ida-microcode/), [ida-asm](/BinaryAnalysis/ida-asm/)) for lifting binary functions into various graphs.
- [Preprocess](/Preprocess/): contains scripts for graph normalization and encoding.
- [Models](/Models/): contains the neural network model and related experiment configs.
- [Postprocess](/Postprocess/): contains scripts for testing-pair generation, fast evaluation, and visualization.
- [Binaries](/Binaries/): contains raw binaries of the datasets. You can download the binaries from [here](https://drive.google.com/drive/folders/1NaFT5AvnVcqj6ZNOq1TDg2_7nHjxAyjY?usp=drive_link).
- [IDBs](/IDBs/): where the IDA Pro databases (IDBs) are stored after analysis. IDBs are generated via a Python script and IDA Pro. Available at [here](https://drive.google.com/drive/folders/1qjeGxS0ZocbctOoetHCg8Z42558JwhVz?usp=drive_link).
- [GDBs](/GDBs/): where the Ghidra databases (GDBs) are stored after analysis. GDBs are generated via a Java script and Ghidra. Available at [here](https://drive.google.com/drive/folders/15WC0rRCzG5DswM5BS_Qf-ERxJur9Ci3_?usp=drive_link).
- [DBs](/DBs/): contains description files and feature files (including the extracted graphs) of the datasets. Available at [here](https://drive.google.com/drive/folders/1yURsIUSDvDENW7Y_jaZ9kG7Cw58fHmBU?usp=drive_link).
- [Inputs](/Inputs/): contains the inputs for the neural network models (the outputs of the preprocessing step). Available at [here](https://drive.google.com/drive/folders/1eRenw1qs2wy2lsY7n0vL_cGns30JOd8V?usp=drive_link).
- [Outputs](/Outputs/): contains the outputs of the neural network models (checkpoint files, inferred embeddings, logs, and config files) and the outputs of fast evaluation (`summary_*.csv` and `*_MRR_Recall_max.csv` files). Available at [here](https://drive.google.com/drive/folders/1tZ1aP1u6t8Q3aiMVA0SrkVu9TgGxexXo?usp=drive_link).

You can download the whole artifact package from [here](https://drive.google.com/drive/folders/1C0nYCThX3jdDWygqMoOU6yX6H14hWAT0?usp=drive_link).

## How to reproduce the experiments

We provide two ways to reproduce the experiments in the paper: (1) Quick Evaluation using the provided intermediate results; (2) Full Pipeline from binary lifting to result analysis.

> Note: you need to adjust the paths in the commands below according to your local setup (like `/path/to/DBs/`, `/path/to/Inputs/`, `/path/to/Outputs/`). Config files also expand `${MLBCSD_DATA_ROOT}` and `${MLBCSD_RESULTS_ROOT}`.

> The data we used to plot the figures and tables in the paper are provided in the [Results](/Results/) folder. You can directly use them to plot the figures and tables in the paper.



## Quick Evaluation

If you only want to quickly evaluate the results reported in the paper, you can directly use the provided intermediate results in the [DBs](/DBs/), [Inputs](/Inputs/), and [Outputs](/Outputs/) folders.
Please follow the steps below:

1. Download the [DBs](/DBs/), [Inputs](/Inputs/), and [Outputs](/Outputs/) folders from the provided links.
2. Go to the `Postprocess/2.summarize_results` folder.
3. Run the following command to summarize the results:

```sh
python collect_stats.py /path/to/DBs/Dataset-1/pairs/experiments/ /path/to/Outputs/EXPs/ one
python collect_stats.py /path/to/DBs/Dataset-2/pairs/experiments/ /path/to/Outputs/EXPs/ two
```

This script will generate summary files like `summary_*.csv` and `*_MRR_Recall_max.csv` in the specified output directory.
4. Run the following command to summarize the results for vulnerability search:

```sh
python vuln_search.py /path/to/DBs/Dataset-3/matched.json /path/to/Outputs/EXPs/pdg-opcxxx/Output-pdg-opcxxx-ggnn/0/last/testing_Dataset-3.pkl pdg_ggnn
# overlap experiment
python vuln_search.py --compare /path/to/DBs/Dataset-3/matched.json /path/to/Outputs/EXPs/pdg-opcxxx/Output-pdg-opcxxx-ggnn/0/last/testing_Dataset-3.pkl /path/to/Outputs/EXPs/acfg-ir/Output-acfg-opcxxx-microcode/0/last/testing_Dataset-3.pkl threshold:0.3 compare_mcfg_pdg_ggnn
# combination experiment
python vuln_search_comb.py --combine /path/to/DBs/Dataset-3/matched.json /path/to/Outputs/EXPs/pdg-opcxxx/Output-pdg-opcxxx-ggnn/0/last/testing_Dataset-3.pkl /path/to/Outputs/EXPs/acfg-ir/Output-acfg-opcxxx-microcode/0/last/testing_Dataset-3.pkl --output ./vuln_results_combine/mcfg_pdg_ggnn
```

This script will generate vulnerability search results in the specified output directory. Change the model name and embedding paths accordingly.
5. Run the following command to summarize the results for interpretability analysis:

```sh
python collect_explain.py /path/to/Outputs/EXPs/dfg-opcxxx/Output-dfg-opcxxx-ggnn/explanations/explanation_summary.pkl explain_results/dfg_opc.csv
python collect_edge_types.py sog /path/to/Outputs/EXPs/sog-opcxxx/Output-sog-opcxxx-ggnn/explanations/explanation_summary.pkl edge_types/sog_opc.csv 1.0 0.75 0.5 0.25
```

This script will generate interpretability analysis results in the specified output directory.
6. Visualize the results:
You can then use the scripts in `Postprocess/3.pp_results` to print tables and plot figures as shown in the paper.

## Full Pipeline

If you want to reproduce the full pipeline from binary lifting to result analysis, please follow the steps below.

### 0. Setup

Prepare the environment: `Java 11`, `Ghidra 10.2.3`, `IDA Pro 9.0`.

```sh
conda env create -f environment.yml
conda activate ml-bcsd

export MLBCSD_CODE_ROOT=/path/to/empirical_graphs_used_in_ML-BCSD
export MLBCSD_DATA_ROOT=/path/to/mlbcsd-data
export MLBCSD_RESULTS_ROOT=/path/to/mlbcsd-results
export GHIDRA_HOME=/path/to/ghidra_10.2.3
export IDA_PATH=/path/to/idapro-9.0/idat64
```

BDG preprocessing uses a newer stack in `[environment-bdg.yml](environment-bdg.yml)` (`conda activate ml-bcsd-bdg`). Lifting needs a licensed IDA Pro install and/or Ghidra; those tools are not redistributed.

### 1. Lifting binary functions to graph representations

> If you are only interested in running experiments on the three datasets used in the paper, you can skip this step since we have provided all the intermediate results you need in the [DBs](/DBs/) folder.

For graphs lifted by Ghidra, you need to run:

```sh
cd BinaryAnalysis/ghidra
python lifter.py --dataset Dataset-x --graph_type graph_type --output_dir /path/to/output_dir
```

This script first gets function lists of the processed dataset (for example Dataset-1) by `get_funlists_drivers`, then lifts these functions to the corresponding graph representation in multiple threads by `getGraphMultithread`. You can pass different graph types as parameters, e.g., `CFG`, `DFG`, `DDSG`, `PDG`, `SOG`.

For graphs lifted by IDA Pro, you need to run:

```sh
cd BinaryAnalysis/ida-microcode/IDA_xxx
# or: cd BinaryAnalysis/ida-asm/IDA_xxx
python cli_xxx.py -j /path/to/selected_functions.json -o /path/to/output_dir -n number_workers
```

These scripts lift selected functions to the corresponding graph representation in multiple threads, e.g., `CFG`, `BDG`, `LSFG`.

**Examples**
For Dataset-1, to lift functions to DFGs using Ghidra:

```sh
cd BinaryAnalysis/ghidra
python lifter.py --dataset Dataset-1 --graph_type DFG --output_dir /path/to/DBs/Dataset-1/features/ --split train
```

this will generate DFG graphs under `/path/to/DBs/Dataset-1/features/training/DFG_pcode_Dataset-1_train/`, as shown in the following structure:

```
/path/to/DBs/Dataset-1/features/training/DFG_pcode_Dataset-1_train/
├── arm32-clang-3.5-O0_afalg.so.json
├── arm32-clang-3.5-O0_curl.json
├── arm32-clang-3.5-O0_dasync.so.json
├── arm32-clang-3.5-O0_fips.so.json
├── arm32-clang-3.5-O0_libcrypto.so.3.json
...
```

For Dataset-1, to lift functions to BDGs using IDA Pro:

```sh
cd BinaryAnalysis/ida-microcode/IDA_bdg_disasm
python cli_bdg_disasm.py -j /path/to/DBs/Dataset-1/features/training/selected_training_Dataset-1.json -o /path/to/DBs/Dataset-1/features/training/bdg_disasm_Dataset-1_training -n 8
```

this will generate BDG graphs in `/path/to/DBs/Dataset-1/features/training/bdg_disasm_Dataset-1_training/`, as shown in the following structure:

```
/path/to/DBs/Dataset-1/features/training/bdg_disasm_Dataset-1_training/
├── arm32-clang-3.5-O0_afalg.so.json
├── arm32-clang-3.5-O0_curl.json
├── arm32-clang-3.5-O0_dasync.so.json
├── arm32-clang-3.5-O0_fips.so.json
├── arm32-clang-3.5-O0_libcrypto.so.3.json
...
```



### 2. Preprocessing

The second step is graph normalization and encoding.

**Examples**
For BDG graphs, you need to run (in the `ml-bcsd-bdg` environment):

```sh
cd Preprocess/bdg
# get the opcode dictionary from the training set
python gnn_preprocessing_bdg.py --training -i /path/to/DBs/Dataset-1/features/training/bdg_disasm_Dataset-1_training/ -o /path/to/Inputs/Dataset-1_training/ -l bdg
# others
python gnn_preprocessing_bdg.py -d /path/to/Inputs/Dataset-1_training/opcodes_dict_bdg.json -i /path/to/DBs/Dataset-1/features/validation/bdg_disasm_Dataset-1_validation/ -o /path/to/Inputs/Dataset-1_validation/ -l bdg
```

This script normalizes and encodes BDG graphs using the provided opcode dictionary. Other graph types can be preprocessed similarly by using their corresponding scripts in the `Preprocess` folder.

### 3. Model training and inference

You can train the model using the preprocessed inputs from step 2.

```sh
cd Models
python main.py --cfg ./cfgs/train/ggnn/dfg_opcxxx_ggnn.json --dataset=one --train --inputdir "$MLBCSD_DATA_ROOT/DBs" -o "$MLBCSD_RESULTS_ROOT/EXPs/dfg-opcxxx" --repeats 10
```

This script will train a GGNN model on DFG graphs with opcode features. Repeat directories are `$outputdir/0` … `$outputdir/9`. You can modify the configuration file to change the model architecture or training parameters.
For inference, you can run:

```sh
cd Models
python main.py --cfg ./cfgs/train/ggnn/dfg_opcxxx_ggnn.json --dataset=one --test --inputdir "$MLBCSD_DATA_ROOT/DBs" -o "$MLBCSD_RESULTS_ROOT/EXPs/dfg-opcxxx"
```

This script will generate embeddings for the test set using the trained model.
For explanations used in interpretability analysis, you can run:

```sh
cd Models
python main.py --cfg ./cfgs/explain/ggnn/dfg_opc.json --dataset=one --explain --inputdir "$MLBCSD_DATA_ROOT/DBs" -o "$MLBCSD_RESULTS_ROOT/EXPs/dfg-opcxxx/explanations"
```

This script will generate explanations for the model's predictions. Explain configs load repeat `0` from the same output layout by default.

### 4. Result Analysis

4.1 Generate Testing Pairs

```sh
cd Postprocess/1.generate_testing
python testing_generator.py /path/to/DBs/Dataset-1/pairs/experiments configures/d1/xo-1000-10000_Ds1.json
```

This script generates testing pairs for evaluation, which will be saved in the specified output folder. All configs are set in the `configures` folder.

4.2 Summarize Results
This step evaluates the results with generated `pos-*.csv` files, `neg-*.csv` files, and embeddings of the testing dataset.

```sh
cd Postprocess/2.summarize_results
python collect_stats.py /path/to/DBs/Dataset-2/pairs/experiments/ /path/to/Outputs/EXPs/ two
```

This script will generate summary files like `summary_*.csv` and `*_MRR_Recall_max.csv` in the specified output directory. There are also other scripts for different evaluation settings; please see `Postprocess/2.summarize_results/` for details.

## Acknowledgements

Parts of this project are inspired by or adapted from prior open-source implementations ([HermesSim](https://github.com/NSSL-SJTU/HermesSim), [SigmaDiff](https://github.com/yijiufly/SigmaDiff), [CiscoStudy](https://github.com/Cisco-Talos/binary_function_similarity)). We thank the authors of those projects and list them here for proper credit.

## Citation and license

Cite DOI [10.1145/3832258](https://doi.org/10.1145/3832258). See `[CITATION.cff](CITATION.cff)`.

MIT License. Third-party notices: `[NOTICE](NOTICE)`.