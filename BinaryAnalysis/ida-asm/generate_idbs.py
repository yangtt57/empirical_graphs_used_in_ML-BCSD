import click
import subprocess
import os
from os import getenv
from os import makedirs
from os import mkdir
from os import walk
from os.path import abspath
from os.path import dirname
from os.path import isdir
from os.path import isfile
from os.path import join
from os.path import relpath
from os.path import samefile
from multiprocessing import Pool, cpu_count, Manager
from functools import partial
import time


BIN_FOLDER = join(dirname(dirname(abspath(__file__))), '../Binaries')
IDB_FOLDER = join(dirname(dirname(abspath(__file__))), '../IDBs')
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


def export_idb(input_path, output_path, ida_path, log_path):
    """Launch IDA Pro and export the IDB. Inner function."""
    try:
        if isfile(output_path):
            print("[√] {} already exists.".format(output_path))
            return True

        print("[*] Exporting IDB: {} -> {}".format(input_path, output_path))
        ida_output = str(subprocess.check_output([
            ida_path,
            "-L{}".format(log_path),  # name of the log file. "Append mode"
            "-a-",  # enables auto analysis
            "-B",  # batch mode. IDA will generate .IDB and .ASM files
            "-o{}".format(output_path),
            input_path
        ], stderr=subprocess.STDOUT))

        if not isfile(output_path):
            print("[!] Error: file {} not found".format(output_path))
            print(ida_output)
            return False

        print("[√] Successfully exported: {}".format(output_path))
        return True

    except Exception as e:
        print("[!] Exception in export_idb for {}\n{}".format(input_path, e))
        return False


def export_idb_worker(task, ida_path, log_path):
    """Worker function for multiprocessing."""
    input_path, output_path = task
    return export_idb(input_path, output_path, ida_path, log_path)


def collect_tasks(input_folder, output_folder):
    """Collect all tasks (binary -> IDB) to be processed."""
    tasks = []

    if not isdir(output_folder):
        makedirs(output_folder, exist_ok=True)

    for root, _, files in walk(input_folder):
        for fname in files:
            if fname.endswith(".log") \
                    or fname.endswith(".idb") \
                    or fname.endswith(".i64"):
                continue

            tmp_out = output_folder
            if not samefile(root, input_folder):
                tmp_out = join(
                    output_folder,
                    relpath(root, input_folder))
                if not isdir(tmp_out):
                    makedirs(tmp_out, exist_ok=True)

            input_path = join(root, fname)
            output_path = join(tmp_out, fname + ".i64")
            tasks.append((input_path, output_path))

    return tasks


def directory_walk(input_folder, output_folder, num_workers=None):
    """Walk the directory tree and launch IDA Pro in parallel."""
    try:
        print("\n" + "="*80)
        print("[*] Input folder:  {}".format(input_folder))
        print("[*] Output folder: {}".format(output_folder))

        if not input_folder or not output_folder:
            print("[!] Error: missing input/output folder")
            return

        # Collect all tasks
        print("[*] Collecting tasks...")
        tasks = collect_tasks(input_folder, output_folder)
        total_tasks = len(tasks)
        print("[*] Total tasks to process: {}".format(total_tasks))

        if total_tasks == 0:
            print("[*] No tasks to process")
            return

        # Determine number of worker processes
        print("[*] Using {} worker processes".format(num_workers))

        # Create the worker function
        worker_func = partial(export_idb_worker,
                             ida_path=IDA_PATH,
                             log_path=LOG_PATH)

        # Process tasks with a process pool
        start_time = time.time()
        export_success = 0
        export_error = 0

        with Pool(processes=num_workers) as pool:
            results = pool.map(worker_func, tasks)

            # Aggregate results
            export_success = sum(results)
            export_error = len(results) - export_success

        elapsed_time = time.time() - start_time

        print("\n" + "="*80)
        print("[*] Processing completed!")
        print("[√] Successfully exported: {}".format(export_success))
        print("[!] Failed: {}".format(export_error))
        print("[*] Total time: {:.2f} seconds".format(elapsed_time))
        print("[*] Average time per file: {:.2f} seconds".format(
            elapsed_time / total_tasks if total_tasks > 0 else 0))
        print("="*80 + "\n")

    except Exception as e:
        print("[!] Exception in directory_walk\n{}".format(e))


@click.command()
@click.option('--db1', is_flag=True, help='Process Dataset-1')
@click.option('--db2', is_flag=True, help='Process Dataset-2')
@click.option('--db3', is_flag=True, help='Process Dataset-3')
@click.option('--dbvuln', is_flag=True, help='Process Dataset-Vulnerability')
@click.option('--test', is_flag=True, help='Process test binaries')
@click.option('--workers', '-w', default=None, type=int,
              help='Number of worker processes (default: auto)')
def main(db1, db2, db3, dbvuln, test, workers):
    """Launch IDA Pro and export the IDBs using multiprocessing."""
    if not isfile(IDA_PATH):
        print("[!] Error: IDA_PATH:{} not valid".format(IDA_PATH))
        print("Use 'export IDA_PATH=/full/path/to/idat64'")
        return

    no_action = True

    if db1:
        no_action = False
        print("\n" + "="*80)
        print("Processing Dataset-1")
        print("="*80)
        directory_walk(
            join(BIN_FOLDER, 'Dataset-1'),
            join(IDB_FOLDER, 'Dataset-1'),
            num_workers=workers)

    if db2:
        no_action = False
        print("\n" + "="*80)
        print("Processing Dataset-2")
        print("="*80)
        directory_walk(
            join(BIN_FOLDER, 'Dataset-2'),
            join(IDB_FOLDER, 'Dataset-2'),
            num_workers=workers)

    if db3:
        no_action = False
        print("\n" + "="*80)
        print("Processing Dataset-3")
        print("="*80)
        directory_walk(
            join(BIN_FOLDER, 'Dataset-3/bins_reorganized'),
            join(IDB_FOLDER, 'Dataset-3'),
            num_workers=workers)

    if dbvuln:
        no_action = False
        print("\n" + "="*80)
        print("Processing Dataset-Vulnerability")
        print("="*80)
        directory_walk(
            join(BIN_FOLDER, 'Dataset-Vulnerability'),
            join(IDB_FOLDER, 'Dataset-Vulnerability'),
            num_workers=workers)

    if test:
        no_action = False
        output_folder = join(IDB_FOLDER, "Dataset-1")
        if not isdir(output_folder):
            mkdir(output_folder)

        tasks = []
        for k, v in TEST_BINARIES.items():
            output_path = join(output_folder, v)
            input_path = join(BIN_FOLDER, "Dataset-1", k)
            tasks.append((input_path, output_path))

        worker_func = partial(export_idb_worker,
                             ida_path=IDA_PATH,
                             log_path=LOG_PATH)

        with Pool(processes=workers if workers else 4) as pool:
            results = pool.map(worker_func, tasks)

        print("[√] Test binaries processed: {} succeeded, {} failed".format(
            sum(results), len(results) - sum(results)))

    if no_action:
        print("Please, select a Dataset to process. --help for options")
    else:
        print("\n" + "="*80)
        print("All processing completed!")
        print("="*80 + "\n")
    return


if __name__ == "__main__":
    main()