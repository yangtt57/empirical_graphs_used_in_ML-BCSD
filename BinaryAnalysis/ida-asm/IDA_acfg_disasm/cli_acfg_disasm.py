#!/usr/bin/env python3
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
#  cli_acfg_disasm.py - Call IDA_acfg_disasm.py IDA script.                  #
#                                                                            #
##############################################################################

import click
import json
import subprocess
import time
import multiprocessing as mp
from functools import partial
import ntpath

from os import getenv
from os.path import abspath
from os.path import basename
from os.path import dirname
from os.path import isfile
from os.path import join

IDA_PATH = getenv("IDA_PATH", "/path/to/tools/idapro-9.0/idat64")
IDA_PLUGIN = join(dirname(abspath(__file__)), 'IDA_acfg_disasm.py')
REPO_PATH = dirname(dirname(dirname(abspath(__file__))))
LOG_PATH = "logs/acfg_disasm_log.txt"


def process_idb(idb_rel_path, json_path, output_dir):
    """Process a single IDB file."""
    try:
        # Check if output JSON already exists
        output_name = ntpath.basename(idb_rel_path.replace(".i64", "_acfg_disasm.json").replace(".idb", "_acfg_disasm.json"))
        output_path = join(output_dir, output_name)

        if isfile(output_path):
            print("[D] Skipping {} (output already exists)".format(idb_rel_path))
            return (idb_rel_path, True, "Skipped (already exists)")

        print("\n[D] Processing: {}".format(idb_rel_path))

        # Convert the relative path into a full path
        # idb_rel_path = idb_rel_path.replace("x86", "x86_32").replace("x64", "x86_64")
        idb_path = join(REPO_PATH, "../"+idb_rel_path)
        print("[D] IDB full path: {}".format(idb_path))

        if not isfile(idb_path):
            print("[!] Error: {} does not exist".format(idb_path))
            return (idb_rel_path, False, "File does not exist")

        cmd = [IDA_PATH,
               '-A',
               '-L{}_{}'.format(LOG_PATH.replace('.txt', ''), idb_rel_path.replace('/', '_').replace('.', '_') + '.txt'),
               '-S{}'.format(IDA_PLUGIN),
               '-Oacfg_disasm:{}:{}:{}'.format(
                   json_path,
                   idb_rel_path,
                   output_dir),
               idb_path]

        print("[D] cmd: {}".format(cmd))

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = proc.communicate()

        if proc.returncode == 0:
            print("[D] {}: success".format(idb_path))
            return (idb_rel_path, True, None)
        else:
            error_msg = "returncode={}".format(proc.returncode)
            print("[!] Error in {} ({})".format(idb_path, error_msg))
            return (idb_rel_path, False, error_msg)

    except Exception as e:
        print("[!] Exception processing {}: {}".format(idb_rel_path, e))
        return (idb_rel_path, False, str(e))


@click.command()
@click.option('-j', '--json-path', required=True,
              help='JSON file with selected functions.')
@click.option('-o', '--output-dir', required=True,
              help='Output directory.')
@click.option('-n', '--num-workers', default=mp.cpu_count(),
              help='Number of parallel workers (default: CPU count).')
def main(json_path, output_dir, num_workers):
    """Call IDA_acfg_disasm.py IDA script in parallel."""
    try:
        if not isfile(IDA_PATH):
            print("[!] Error: IDA_PATH:{} not valid".format(IDA_PATH))
            print("Use 'export IDA_PATH=/full/path/to/idat64'")
            return

        print("[D] JSON path: {}".format(json_path))
        print("[D] Output directory: {}".format(output_dir))
        print("[D] Number of workers: {}".format(num_workers))

        if not isfile(json_path):
            print("[!] Error: {} does not exist".format(json_path))
            return

        with open(json_path) as f_in:
            jj = json.load(f_in)

        idb_list = list(jj.keys())
        print("[D] Total IDBs to process: {}".format(len(idb_list)))

        start_time = time.time()

        # Create a partial function with fixed parameters
        process_func = partial(process_idb, json_path=json_path, output_dir=output_dir)

        # Use multiprocessing pool
        with mp.Pool(processes=num_workers) as pool:
            results = pool.map(process_func, idb_list)

        end_time = time.time()

        # Count successes, errors, and skipped
        success_cnt = sum(1 for _, success, msg in results if success and (msg is None or msg == "Skipped (already exists)"))
        skipped_cnt = sum(1 for _, success, msg in results if success and msg == "Skipped (already exists)")
        error_cnt = sum(1 for _, success, _ in results if not success)

        # Print summary
        print("\n" + "="*80)
        print("Summary:")
        print("="*80)
        print("[D] Elapsed time: {:.2f} seconds".format(end_time - start_time))
        print("# IDBs correctly processed: {}".format(success_cnt - skipped_cnt))
        print("# IDBs skipped (already exists): {}".format(skipped_cnt))
        print("# IDBs with errors: {}".format(error_cnt))

        # Print error details
        if error_cnt > 0:
            print("\nErrors:")
            for idb_path, success, error_msg in results:
                if not success:
                    print("  - {}: {}".format(idb_path, error_msg))

        # Write summary to log
        with open(LOG_PATH, "a+") as f_out:
            f_out.write("\n" + "="*80 + "\n")
            f_out.write("Summary:\n")
            f_out.write("elapsed_time: {:.2f}\n".format(end_time - start_time))
            f_out.write("success_cnt: {}\n".format(success_cnt - skipped_cnt))
            f_out.write("skipped_cnt: {}\n".format(skipped_cnt))
            f_out.write("error_cnt: {}\n".format(error_cnt))
            f_out.write("="*80 + "\n")

    except Exception as e:
        print("[!] Exception in cli_acfg_disasm\n{}".format(e))


if __name__ == '__main__':
    main()