import argparse
import json
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm

CODE_ROOT = Path(
    os.environ.get("MLBCSD_CODE_ROOT", Path(__file__).resolve().parents[1])
).expanduser()
DATA_ROOT = Path(os.environ.get("MLBCSD_DATA_ROOT", CODE_ROOT)).expanduser()
DEFAULT_GRAPH_DIR = (
    DATA_ROOT
    / "DBs"
    / "Dataset-3"
    / "features"
    / "sog_pcode_Dataset-3_testing"
)

def get_graph_sizes_data(dataset_path):
    graph_sizes = {
        "idb_path": [],
        "fva": [],
        "sizes": [],
    }
    dataset_path = Path(dataset_path)
    for fp in tqdm(list(dataset_path.iterdir())):
        if not fp.is_file():
            continue
        with fp.open("r") as f:
            try:
                d = json.load(f)
            except Exception as e:
                print(fp)
                print(e)
        idb_path = list(d.keys())[0]
        d = d[idb_path]
        n = len(d)
        graph_sizes["idb_path"].extend([idb_path] * n)
        for fva, f_data in d.items():
            graph_sizes["fva"].append(fva)
            graph_sizes["sizes"].append(len(f_data['SOG']['nodes']))
    return graph_sizes


def parse_args():
    parser = argparse.ArgumentParser(
        description="Add graph-size information to a Dataset-3 function CSV."
    )
    parser.add_argument("dataset_csv", type=Path)
    parser.add_argument(
        "--graphs-dir",
        type=Path,
        default=DEFAULT_GRAPH_DIR,
        help="Directory containing Dataset-3 SOG JSON files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ds_info_csv = args.dataset_csv
    d = pd.DataFrame(get_graph_sizes_data(args.graphs_dir), copy=False)
    df = pd.read_csv(ds_info_csv).merge(
        d, how="left", on=["idb_path", "fva"], copy=False,
    )
    output_csv = ds_info_csv.with_name(f"{ds_info_csv.stem}_with_size.csv")
    df.to_csv(output_csv)
