'''
    a script to generate p-code graph from binary
        envs: ghidra scripts in ghidra_scripts
'''

import os
import json
from datetime import datetime
import sys
import time
import argparse
from pathlib import Path

from tqdm import tqdm
import numpy as np
import multiprocessing
import shutil

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MLBCSD_DATA_ROOT", REPO_ROOT)).expanduser()
ghidra_home = os.environ.get("GHIDRA_HOME", "")
script_path = os.environ.get(
    "MLBCSD_GHIDRA_SCRIPT_PATH", str(Path(__file__).resolve().parent / "src")
)
ghidra_project_root = Path(
    os.environ.get("MLBCSD_GHIDRA_PROJECT_ROOT", DATA_ROOT / "GDBs")
).expanduser()
script_name = "BuildGraph.java"
pre_script = "DisableAutoAnalysisOptions.java"
output_path = ""


def get_filenames(path):
    return os.listdir(path)


# path must end with "/"
def mod2path(mod = "train", err = "mod2path"):
    if mod == "train":
        mod = "training/"
    elif mod == "test":
        mod = "testing/"
    elif mod == "valid":
        mod = "validation/"
    elif mod == "debug":
        mod = "debug/"
    else:
        print("error in " + err)
        return None
    return mod

def get_prj_dir(ds_name = "ds1"):
    mapping = {
        "ds1": "Dataset-1",
        "ds2": "Dataset-2",
        "ds3": "Dataset-3",
    }
    dataset_dir = mapping.get(ds_name)
    return str(ghidra_project_root / dataset_dir) if dataset_dir else None

def dataset_to_key(dataset):
    mapping = {
        "Dataset-1": "ds1",
        "Dataset-2": "ds2",
        "Dataset-3": "ds3",
        "ds1": "ds1",
        "ds2": "ds2",
        "ds3": "ds3",
    }
    return mapping.get(dataset)


# read jsons from dataset, output the target fun lists in txt
def get_funlists(jsons_path, output_path):
    js_namelist = get_filenames(jsons_path) # [arm64-gcc-7-Os_fips.so_acfg_disasm.json, ...]
    # print("[get_funclits]: ", js_namelist[0])
    # exit(0)
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    with open(output_path + "name_path.txt", "a") as map:
        for js_name in tqdm(js_namelist):
            with open(jsons_path + js_name, "r") as f:
                js = json.load(f)
                bin_path = ""
                target_funs = []
                for bin in js:
                    # bin = IDBs/Dataset-1/openssl/arm64-gcc-7-Os_fips.so.i64
                    bin_path = bin
                    for fun in js[bin]:
                        # fun = 0x3ca58
                        if fun != "arch":
                            target_funs.append(fun['start_ea'])
                            ## TODO
                            # target_funs.append(fun) if  "Dataset-1" in jsons_path else target_funs.append(fun['start_ea'])
                            # print(fun)
                    target_bin_path = "../" + bin[:-4]

                target_info_name = target_bin_path.split("/")[-1] + ".txt"
                map.write(target_info_name+" "+bin_path + "\n")
                with open(output_path + target_info_name, 'w') as tmp_f:
                    for fun in target_funs:
                        # tmp_f.write(fun)
                        tmp_f.write(fun + "\n")

def get_funlists_drivers(dataset, mod):
    if dataset == 'Dataset-1':
        get_funlists_driver1(mod)
    elif dataset == 'Dataset-2':
        get_funlists_driver2()
    elif dataset == 'Dataset-3':
        get_funlists_driver3()

def get_funlists_driver1(mod):
    mod = mod2path(mod, "get_funlists_driver")
    if mod is None: return
    if not os.path.exists("../DBs/Dataset-1/index/"):
        os.makedirs("../DBs/Dataset-1/index/")
    if not os.path.exists("../DBs/Dataset-1/index/"+mod):
        os.makedirs("../DBs/Dataset-1/index/"+mod)
    get_funlists("../DBs/Dataset-1/cfg_summary/" + mod,
                 "../DBs/Dataset-1/index/" + mod)


def get_funlists_driver2():
    if not os.path.exists("../DBs/Dataset-2/index/"):
        os.makedirs("../DBs/Dataset-2/index/")

    get_funlists("../DBs/Dataset-2/cfg_summary/",
                 "../DBs/Dataset-2/index/")

def get_funlists_driver3():
    if not os.path.exists("../DBs/Dataset-3/index/"):
        os.makedirs("../DBs/Dataset-3/index/")

    get_funlists("../DBs/Dataset-3/cfg_summary/",
                 "../DBs/Dataset-3/index/")

def validate_json(json_path, max_retries=3):
    try:
        with open(json_path, 'r') as f:
            json.load(f)
        return True
    except (json.JSONDecodeError, FileNotFoundError, IOError) as e:
        print(f"JSON validation failed for {json_path}: {e}")
        return False

def run_ghidra(ctt, output_path, index_path, dataset, ghidra_home, script_path, graph_type):
    for line in tqdm(ctt):

        txt_name = line.split(" ")[0]
        funlist_path = index_path + txt_name
        bin_path = "../" + line.split(" ")[1][:-5]
        idb_path = line.split(" ")[1][:-1]

        if dataset == 'Dataset-3':
            output_json_path = output_path + "output/" + txt_name.replace("x86", "x86_32").replace("x64", "x86_64")[:-4] + ".json"
           #  print(f"output_json_path: {output_json_path}")
        else:
            output_json_path = output_path + "output/" + txt_name[:-4] + ".json"
       #  print(f"output_json_path: {output_json_path}")
        if os.path.isfile(output_json_path):
            if validate_json(output_json_path):
               #  print("already exist and valid: ", output_json_path)
                continue
            else:
                print("JSON file exists but is corrupted, will regenerate: ", output_json_path)
                os.remove(output_json_path)

            # ghidra_headless_cmd = ghidra_home + "support/analyzeHeadless " + prj_path + " " + "test_dataset1_0911 " + \
            #                       "-import " + bin_path + " -overwrite -scriptPath " + script_path + " -preScript " + pre_script + \
            #                       " -postScript  "+script_name+ " "+ \
            #                       txt_name[:-4] + " " + funlist_path + " " + output_path+ " " + idb_path + " " + graph_type + " -noanalysis"
        prj_name = txt_name[:-4] + '_prj'
        prj_root = get_prj_dir(dataset_to_key(dataset))
        if prj_root is None:
            print(f"Unknown dataset for project dir: {dataset}")
            continue
        prj_path = os.path.join(prj_root, prj_name)
        if dataset == 'Dataset-3':
            txt_name = txt_name.replace("x86", "x86_32").replace("x64", "x86_64")
        ghidra_cmd = (
            f"{ghidra_home}/support/analyzeHeadless {prj_path} {prj_name} -process {txt_name[:-4]} -noanalysis -readOnly "
            f"-scriptPath {script_path} "
            f"-postScript {script_name} "
            f"{txt_name[:-4]} {funlist_path} {output_path} {idb_path} {graph_type}"
        )

        print(ghidra_cmd)
        os.system(ghidra_cmd)


def getGraphMultithread(mod="train", p_num=16, graph_type='PDG', index='index', dataset='Dataset-1', output_dir=None):
    mod = mod2path(mod, "get_"+graph_type+"_wt_list")
    if mod is None:
        return
    mod_dir = mod.rstrip("/")

    global output_path
    if output_dir:
        output_base = output_dir
    else:
        output_base = f"../DBs/{dataset}/{graph_type}"
    output_path = os.path.join(output_base, mod_dir) + "/"
    print(output_path)
    prj_path = output_path + "prj/"
    if dataset == 'Dataset-1':
        index_path = f"../DBs/Dataset-1/{index}/" + mod_dir + "/"
    elif dataset == 'Dataset-2':
        index_path = f"../DBs/Dataset-2/{index}/"
    elif dataset == 'Dataset-3':
        index_path = f"../DBs/Dataset-3/{index}/"
    else:
        print(f"Unknown dataset: {dataset}")
        return
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    if not os.path.exists(output_path+"output/"):
        os.makedirs(output_path+"output/")
    if not os.path.exists(prj_path):
        os.makedirs(prj_path)

    with open(f"{index_path}/name_path.txt", 'r') as txt:
        ctt = txt.readlines()
        # print(ctt)
        ctt_spl = np.array_split(ctt, p_num)
        print(ctt)
        print(len(ctt))

        pool = multiprocessing.Pool(processes=p_num)
        for i in range(p_num):
            trd_path = prj_path+"thread"+str(i)+"/"
            if not os.path.exists(trd_path):
                os.makedirs(trd_path)
            pool.apply_async(run_ghidra, args=(ctt_spl[i], output_path, index_path, dataset, ghidra_home, script_path, graph_type))
        # Close the pool to new tasks
        pool.close()
        # Wait for all processes to finish
        pool.join()



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate p-code graphs from binaries.")
    parser.add_argument("--dataset", default="Dataset-1", help="Dataset name (Dataset-1, Dataset-2, Dataset-3)")
    parser.add_argument("--graph_type", default="CFG", help="Graph type, e.g. CFG, SOG, PDG")
    parser.add_argument("--output_dir", default=None, help="Base output directory")
    parser.add_argument("--split", default="train", help="Data split: train/test/valid")
    parser.add_argument("--processes", type=int, default=12, help="Number of worker processes")
    parser.add_argument("--index", default="index", help="Index directory name")
    parser.add_argument(
        "--ghidra-home",
        default=ghidra_home,
        help="Ghidra installation root (or set GHIDRA_HOME)",
    )
    parser.add_argument(
        "--script-path",
        default=script_path,
        help="Directory containing BuildGraph.java",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=ghidra_project_root,
        help="Root for per-dataset Ghidra projects",
    )
    args = parser.parse_args()

    ghidra_home = args.ghidra_home
    script_path = args.script_path
    ghidra_project_root = args.project_root.expanduser()
    analyze_headless = Path(ghidra_home) / "support" / "analyzeHeadless"
    if not ghidra_home or not analyze_headless.is_file():
        parser.error("set --ghidra-home or GHIDRA_HOME to a valid Ghidra installation")

    get_funlists_drivers(args.dataset, args.split)
    getGraphMultithread(args.split, args.processes, args.graph_type, args.index, args.dataset, args.output_dir)
    shutil.move(output_path + '/output', output_path + f'/{args.graph_type}_pcode_{args.dataset}_{args.split}')
    shutil.rmtree(output_path + '/prj')
