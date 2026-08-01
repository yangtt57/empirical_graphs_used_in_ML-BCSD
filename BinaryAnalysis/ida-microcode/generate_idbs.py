#!/usr/bin/env python
# -*- coding: utf-8 -*-

##############################################################################
#                                                                            #
#  Code for the USENIX Security '22 paper:                                   #
#  How Machine Learning Is Solving the Binary Function Similarity Problem.   #
#                                                                            #
#  MIT License                                                               #
#                                                                            #
#  Copyright (c) 2019-2022 Cisco Talos                                       #
#                                                                            #
#  Permission is hereby granted, free of charge, to any person obtaining     #
#  a copy of this software and associated documentation files (the           #
#  "Software"), to deal in the Software without restriction, including       #
#  without limitation the rights to use, copy, modify, merge, publish,       #
#  distribute, sublicense, and/or sell copies of the Software, and to        #
#  permit persons to whom the Software is furnished to do so, subject to     #
#  the following conditions:                                                 #
#                                                                            #
#  The above copyright notice and this permission notice shall be            #
#  included in all copies or substantial portions of the Software.           #
#                                                                            #
#  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,           #
#  EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF        #
#  MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND                     #
#  NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE    #
#  LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION    #
#  OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION     #
#  WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.           #
#                                                                            #
#  generate_idbs.py - Analyse the binary with IDA Pro and save the IDB       #
#                                                                            #
##############################################################################

import click
import subprocess
import os
from os import getenv, makedirs, mkdir, walk
from os.path import abspath, dirname, isdir, isfile, join, relpath, samefile
from concurrent.futures import ProcessPoolExecutor, as_completed

BIN_FOLDER = join(dirname(dirname(abspath(__file__))) + "/../", 'Binaries')
IDB_FOLDER = join(dirname(dirname(abspath(__file__))) +  "/../", 'IDBs')
IDA_PATH = getenv("IDA_PATH", "/path/to/tools/idapro-9.0/idat64")
LOG_PATH = "generate_idbs_log.txt"

TEST_BINARIES = {
    "nmap/arm32-clang-5.0-O0_ncat": "arm32-clang-5.0-O0_ncat.i64",
    "nmap/arm64-clang-7-O2_ncat": "arm64-clang-7-O2_ncat.i64",
    "nmap/mips32-clang-3.5-O0_ncat": "mips32-clang-3.5-O0_ncat.i64",
    "nmap/mips32-clang-7-O3_nmap": "mips32-clang-7-O3_nmap.i64",
    "nmap/mips64-clang-3.5-O0_ncat": "mips64-clang-3.5-O0_ncat.i64",
    "nmap/mips64-clang-3.5-O1_nmap": "mips64-clang-3.5-O1_nmap.i64",
    "nmap/x64-clang-3.5-Os_ncat": "x64-clang-3.5-Os_ncat.i64",
    "nmap/x86-clang-3.5-O0_ncat": "x86-clang-3.5-O0_ncat.i64",
    "nmap/x86-gcc-5-O2_ncat": "x86-gcc-5-O2_ncat.i64",
    "z3/arm64-clang-5.0-O0_z3": "arm64-clang-5.0-O0_z3.i64",
    "z3/x64-clang-3.5-O0_z3": "x64-clang-3.5-O0_z3.i64"
}

def export_idb(args):
    """Launch IDA Pro and export the IDB. Modified for multiprocess. args is (input_path, output_path)"""
    input_path, output_path = args
    try:
        if isfile(output_path):
            print(f"[SKIP] {output_path} already exists.")
            return True, output_path

        print(f"[RUNNING] Export IDB for {input_path} -> {output_path}")
        ida_output = subprocess.check_output([
            IDA_PATH,
            f"-L{LOG_PATH}",
            "-a-",
            "-B",
            f"-o{output_path}",
            input_path
        ], stderr=subprocess.STDOUT)

        if not isfile(output_path):
            print(f"[ERROR] file {output_path} not found after IDA run")
            print(ida_output.decode('utf-8', errors='ignore'))
            return False, output_path

        print(f"[SUCCESS] Exported {output_path}")
        return True, output_path

    except subprocess.CalledProcessError as e:
        print(f"[EXCEPTION] IDA process failed for {input_path}:\n{e.output.decode('utf-8', errors='ignore')}")
        return False, output_path
    except Exception as e:
        print(f"[EXCEPTION] Unexpected error for {input_path}: {e}")
        return False, output_path

def directory_walk(input_folder, output_folder, max_workers=4):
    """Walk the directory tree and launch IDA Pro in parallel."""
    print(f"[INFO] input_folder: {input_folder}")
    print(f"[INFO] output_folder: {output_folder}")

    if not input_folder or not output_folder:
        print("[ERROR] missing input/output folder")
        return

    if not isdir(output_folder):
        makedirs(output_folder)

    # Collect all tasks to process
    tasks = []
    for root, _, files in walk(input_folder):
        for fname in files:
            if fname.endswith(".log") or fname.endswith(".idb") or fname.endswith(".i64"):
                continue
            tmp_out = output_folder
            if not samefile(root, input_folder):
                tmp_out = join(output_folder, relpath(root, input_folder))
                if not isdir(tmp_out):
                    makedirs(tmp_out)
            input_path = join(root, fname)
            output_path = join(tmp_out, fname + ".i64")
            tasks.append((input_path, output_path))

    export_success = 0
    export_error = 0
    error_files = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {executor.submit(export_idb, task): task for task in tasks}
        for future in as_completed(future_to_task):
            success, out_path = future.result()
            if success:
                export_success += 1
            else:
                export_error += 1
                error_files.append(out_path)

    print(f"# IDBs correctly exported: {export_success}")
    print(f"# IDBs error: {export_error}")
    if error_files:
        print(f"[ERROR FILES]: {error_files}")

@click.command()
@click.option('--db1', is_flag=True)
@click.option('--db2', is_flag=True)
@click.option('--dbvuln', is_flag=True)
@click.option('--test', is_flag=True)
@click.option('--workers', default=4, help='Number of parallel processes to use')
def main(db1, db2, dbvuln, test, workers):
    """Launch IDA Pro and export the IDBs."""
    if not isfile(IDA_PATH):
        print(f"[ERROR] IDA_PATH: {IDA_PATH} not valid")
        print("Use 'export IDA_PATH=/full/path/to/idat64'")
        return

    no_action = True
    print(BIN_FOLDER, IDB_FOLDER)
    if db1:
        no_action = False
        directory_walk(
            join(BIN_FOLDER, 'Dataset-1'),
            join(IDB_FOLDER, 'Dataset-1'),
            max_workers=workers)
    if db2:
        no_action = False
        directory_walk(
            join(BIN_FOLDER, 'Dataset-2'),
            join(IDB_FOLDER, 'Dataset-2'),
            max_workers=workers)
    if dbvuln:
        no_action = False
        directory_walk(
            join(BIN_FOLDER, 'Dataset-Vulnerability'),
            join(IDB_FOLDER, 'Dataset-Vulnerability'),
            max_workers=workers)
    if test:
        no_action = False
        output_folder = join(IDB_FOLDER, "Dataset-1")
        if not isdir(output_folder):
            mkdir(output_folder)
        tasks = []
        for k, v in TEST_BINARIES.items():
            output_path = join(output_folder, v)
            if isfile(output_path):
                print(f"[SKIP] {output_path} already exists")
                continue
            tasks.append((join(BIN_FOLDER, "Dataset-1", k), output_path))
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(export_idb, task) for task in tasks]
            for future in as_completed(futures):
                success, out_path = future.result()
                if success:
                    print(f"[SUCCESS] Exported {out_path}")
                else:
                    print(f"[FAIL] Failed to export {out_path}")

    if no_action:
        print("Please, select a Dataset to process. --help for options")
    else:
        print("That's all")

if __name__ == "__main__":
    main()
