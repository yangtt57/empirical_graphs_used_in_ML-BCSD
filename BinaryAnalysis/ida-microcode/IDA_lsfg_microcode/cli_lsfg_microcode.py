#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import click
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from os import getenv
from os.path import abspath, dirname, isfile, join, basename, exists

IDA_PATH = getenv("IDA_PATH", "/path/to/tools/idapro-9.0/idat64")
IDA_PLUGIN = join(dirname(abspath(__file__)), 'IDA_lsfg_microcode.py')
REPO_PATH = dirname(dirname(dirname(abspath(__file__))))
LOG_PATH = "lsfg_microcode_log.txt"

def run_ida_task(args):
    """Task function invoked by the multiprocessing pool."""
    idb_rel_path, json_path, output_dir = args
    fname = basename(idb_rel_path).replace('.i64', '_lsfg_microcode.json')
    target_path = join(output_dir, fname)
    if exists(target_path):
        return (idb_rel_path, True, f"{target_path} already exists")

    idb_path = join(REPO_PATH + "/../", idb_rel_path)
    if not isfile(idb_path):
        return (idb_rel_path, False, f"Error: {idb_path} does not exist")

    cmd = [
        IDA_PATH,
        '-A',
        '-L{}'.format(LOG_PATH),
        '-S{}'.format(IDA_PLUGIN),
        '-Olsfg_microcode:{}:{}:{}'.format(
            json_path,
            idb_rel_path,
            output_dir),
        idb_path
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout, stderr = proc.communicate()

    if proc.returncode == 0:
        return (idb_rel_path, True, "success")
    else:
        return (idb_rel_path, False, f"IDA returncode={proc.returncode}\n{stderr.decode(errors='ignore')}")

@click.command()
@click.option('-j', '--json-path', required=True,
              help='JSON file with selected functions.')
@click.option('-o', '--output-dir', required=True,
              help='Output directory.')
@click.option('-p', '--parallel', default=12,
              help='Number of parallel processes (default: 12)')
def main(json_path, output_dir, parallel):
    """Invoke IDA_lsfg_microcode.py in parallel."""
    if not isfile(IDA_PATH):
        print("[!] Error: IDA_PATH:{} not valid".format(IDA_PATH))
        print("Use 'export IDA_PATH=/full/path/to/idat64'")
        return

    if not isfile(json_path):
        print("[!] Error: {} does not exist".format(json_path))
        return

    with open(json_path) as f_in:
        jj = json.load(f_in)

    tasks = [(idb_rel_path, json_path, output_dir) for idb_rel_path in jj.keys()]
    success_cnt, error_cnt = 0, 0
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=parallel) as executor:
        future_to_task = {executor.submit(run_ida_task, t): t for t in tasks}
        for future in as_completed(future_to_task):
            idb_rel_path, ok, msg = future.result()
            if ok:
                print(f"[+] {idb_rel_path}: {msg}")
                success_cnt += 1
            else:
                print(f"[!] {idb_rel_path}: {msg}")
                error_cnt += 1

    end_time = time.time()
    print("[D] Elapsed time: {}".format(end_time - start_time))
    with open(LOG_PATH, "a+") as f_out:
        f_out.write("elapsed_time: {}\n".format(end_time - start_time))

    print("\n# IDBs correctly processed: {}".format(success_cnt))
    print("# IDBs error: {}".format(error_cnt))

if __name__ == '__main__':
    main()
