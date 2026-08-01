import os
import pickle
import pandas as pd
from pathlib import Path

CODE_ROOT = Path(
    os.environ.get("MLBCSD_CODE_ROOT", Path(__file__).resolve().parents[1])
).expanduser()
DATA_ROOT = Path(os.environ.get("MLBCSD_DATA_ROOT", CODE_ROOT)).expanduser()

def load_pkl(fp):
    print(fp)
    with open(fp, "rb") as f:
        return pickle.load(f)

def get_funcdict_from_pkl(pkl_path):
    pkl = load_pkl(pkl_path)
    # print(x)
    func_dict = {}
    for idb_path in pkl:
        func_dict[idb_path] = []
        for fva in pkl[idb_path]:
            func_dict[idb_path].append(fva)
    return func_dict

def filter_csv(csv_path, pkl_path, output_path):
    func_dict = get_funcdict_from_pkl(pkl_path)
    # print(func_dict)
    print("csv_path: " + str(csv_path))
    print("pkl_path: " + str(pkl_path))
    print("output_path: " + str(output_path))

    func_path = csv_path
    func_list = pd.read_csv(func_path, index_col=0)

    # Define the row filter predicate
    def should_keep_row(row):
        idb_path = row['idb_path']
        fva = row['fva']
        # print(func_dict[idb_path])
        return idb_path in func_dict and fva in func_dict[idb_path]

    # Filter the DataFrame with the predicate
    filtered_df = func_list[func_list.apply(should_keep_row, axis=1)]
    filtered_df.reset_index(drop=True, inplace=True)
    print(filtered_df)

    # Save the filtered DataFrame to a new CSV file
    filtered_df.to_csv(output_path, index=True)

def filter_csv_pairs(csv_path, pkl_path, output_path):
    func_dict = get_funcdict_from_pkl(pkl_path)
    # print(func_dict)
    print("csv_path: " + str(csv_path))
    print("pkl_path: " + str(pkl_path))
    print("output_path: " + str(output_path))

    func_path = csv_path
    func_list = pd.read_csv(func_path, index_col=0)

    # Define the row filter predicate
    def should_keep_row(row):
        idb_path = row['idb']
        fva = row['fva']
        # print(f'idb_path type: {type(idb_path)}, value: {idb_path}')
        # print(f'fva type: {type(fva)}, value: {fva}')
        # print(func_dict[idb_path])
        return idb_path in func_dict and fva in func_dict[idb_path]

    # Filter the DataFrame with the predicate
    filtered_df = func_list[func_list.apply(should_keep_row, axis=1)]
    filtered_df.reset_index(drop=True, inplace=True)
    print(filtered_df)

    # Save the filtered DataFrame to a new CSV file
    filtered_df.to_csv(output_path, index=True)

def get_func_pairs_from_pkl(pkl_path):
    pkl = load_pkl(pkl_path)
    pairs = set()
    for idb_path, funcs in pkl.items():
        for fva in funcs:
            pairs.add((str(idb_path), str(fva)))
    return pairs

def get_common_func_pairs(pkl_paths):
    common_pairs = None
    for pkl_path in pkl_paths:
        pairs = get_func_pairs_from_pkl(pkl_path)
        print(f"{pkl_path}: {len(pairs)} functions")
        if common_pairs is None:
            common_pairs = pairs
        else:
            common_pairs &= pairs
        print(f"current common functions: {len(common_pairs)}")
    return common_pairs or set()

def filter_csv_by_pairs(csv_path, common_pairs, output_path, idb_col="idb_path"):
    print("csv_path: "+str(csv_path))
    print("output_path: "+str(output_path))
    func_list = pd.read_csv(csv_path, index_col=0)

    before = len(func_list)
    mask = func_list.apply(
        lambda row: (str(row[idb_col]), str(row["fva"])) in common_pairs,
        axis=1
    )
    filtered_df = func_list[mask].copy()
    filtered_df.reset_index(drop=True, inplace=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered_df.to_csv(output_path, index=True)
    print(f"kept {len(filtered_df)} / {before}")
    return before, len(filtered_df)

def filter_dataset1_common(inputs_dir, db_dir, output_dir):
    inputs_dir = Path(inputs_dir)
    db_dir = Path(db_dir)
    output_dir = Path(output_dir)
    split_map = {
        "training": {
            "input_dir": inputs_dir / "Dataset-1_training",
            "csvs": [
                ("training_Dataset-1.csv", "idb_path"),
            ],
        },
        "validation": {
            "input_dir": inputs_dir / "Dataset-1_validation",
            "csvs": [
                ("validation_Dataset-1.csv", "idb_path"),
                ("pairs/validation/validation_functions.csv", "idb"),
            ],
        },
        "testing": {
            "input_dir": inputs_dir / "Dataset-1_testing",
            "csvs": [
                ("testing_Dataset-1.csv", "idb_path"),
            ],
        },
    }

    summary = {}
    for split, split_cfg in split_map.items():
        pkl_paths = sorted(split_cfg["input_dir"].glob("*.pkl"))
        if not pkl_paths:
            raise FileNotFoundError(f"No pkl files found in {split_cfg['input_dir']}")

        print(f"\n=== {split}: {len(pkl_paths)} pkl files ===")
        common_pairs = get_common_func_pairs(pkl_paths)
        summary[split] = {"common_functions": len(common_pairs), "csvs": []}

        for rel_csv, idb_col in split_cfg["csvs"]:
            csv_path = db_dir / rel_csv
            out_path = output_dir / rel_csv
            before, after = filter_csv_by_pairs(csv_path, common_pairs, out_path, idb_col)
            summary[split]["csvs"].append((rel_csv, before, after))

    print("\n=== summary ===")
    for split, item in summary.items():
        print(f"{split}: common_functions={item['common_functions']}")
        for rel_csv, before, after in item["csvs"]:
            print(f"  {rel_csv}: {after}/{before}")

if __name__ == '__main__':
    import sys
    import shutil
    #   python Preprocess/csv_filter.py --dataset1-common Inputs DBs/Dataset-1 DBs/Dataset-1_common_pkl_filtered
    if len(sys.argv) > 1 and sys.argv[1] == "--dataset1-common":
        inputs_dir = sys.argv[2] if len(sys.argv) > 2 else "Inputs"
        db_dir = sys.argv[3] if len(sys.argv) > 3 else "DBs/Dataset-1"
        output_dir = sys.argv[4] if len(sys.argv) > 4 else "DBs/Dataset-1_common_pkl_filtered"
        filter_dataset1_common(inputs_dir, db_dir, output_dir)
        sys.exit(0)

    pkl_path = sys.argv[1]
    out_path = sys.argv[2]

    # if os.path.exists(out_path):
    #     shutil.rmtree(out_path)

    if not os.path.exists(out_path):
        os.mkdir(out_path)
        os.mkdir(os.path.join(out_path, "pairs"))
        os.mkdir(os.path.join(os.path.join(out_path, "pairs"), "experiments"))
        os.mkdir(os.path.join(os.path.join(out_path, "pairs"), "validation"))

    # filter_csv(str(DATA_ROOT / "DBs/Dataset-1/training_Dataset-1.csv"),
    #            pkl_path, out_path + "/training_Dataset-1.csv")

    # filter_csv(str(DATA_ROOT / "DBs/Dataset-1/validation_Dataset-1.csv"),
    #            pkl_path.replace("training", "validation"), out_path + "/validation_Dataset-1.csv")
    # filter_csv_pairs(str(DATA_ROOT / "DBs/Dataset-1/pairs/validation/validation_functions.csv"),
    #            pkl_path.replace("training", "validation"), out_path + "/pairs/validation/validation_functions.csv")
    # filter_csv(str(DATA_ROOT / "DBs/Dataset-1/testing_Dataset-1_with_size.csv"),
    #            pkl_path.replace("training", "testing"), out_path + "/testing_Dataset-1_with_size.csv")
    # filter_csv(str(DATA_ROOT / "DBs/Dataset-2/testing_Dataset-2_with_size_ir.csv"),
    #            pkl_path.replace("training", "testing"), out_path + "/testing_Dataset-2_with_size_ir.csv")
    dataset_csv = (
        sys.argv[3]
        if len(sys.argv) > 3
        else str(DATA_ROOT / "DBs/Dataset-3/testing_Dataset-3_with_size.csv")
    )
    filter_csv(dataset_csv,
               pkl_path.replace("training", "testing"), out_path + "/testing_Dataset-3_with_size.csv")
