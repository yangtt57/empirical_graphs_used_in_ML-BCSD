import click
import subprocess
import time
import pandas as pd
import glob
from multiprocessing import Pool, cpu_count
from functools import partial

from os import getcwd
from os import getenv
from os import walk
from os import makedirs
from os.path import abspath
from os.path import dirname
from os.path import isfile
from os.path import join
from os.path import relpath
from os.path import basename
from os.path import splitext
from os.path import exists

IDA_PATH = getenv("IDA_PATH", "/path/to/tools/idapro-9.0/idat64")
IDA_PLUGIN = join(dirname(abspath(__file__)), 'IDA_flowchart.py')
REPO_PATH = dirname(dirname(dirname(abspath(__file__))))
LOG_PATH = "flowchart_log.txt"
CSVS_FOLDER = "./csvs"


def process_idb(idb_info, ida_path, ida_plugin, csvs_folder, log_path):
    """
    Worker function to process a single IDB file.

    Args:
        idb_info: (idb_path, rel_idb_path, csv_filename) tuple
        ida_path: Path to the IDA Pro executable
        ida_plugin: Path to the IDA plugin script
        csvs_folder: Output folder for CSV files
        log_path: Path to the log file

    Returns:
        tuple: (success: bool, csv_path: str or None)
    """
    idb_path, rel_idb_path, csv_filename = idb_info
    output_csv = join(csvs_folder, csv_filename)

    try:
        print("[*] Processing: {}".format(idb_path))

        cmd = [ida_path,
               '-A',    # Auto-analysis mode
               '-L{}'.format(log_path),  # Log file path
               '-S{}'.format(ida_plugin),   # IDA plugin script
               '-Oflowchart:{}:{}'.format(  # Output parameters
                   rel_idb_path,
                   output_csv),
               idb_path]

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = proc.communicate()

        if proc.returncode == 0:
            print("[√] Success: {} -> {}".format(idb_path, csv_filename))
            return (True, output_csv)
        else:
            print("[!] Error in {} (returncode={})".format(
                idb_path, proc.returncode))
            if stderr:
                print("[!] stderr: {}".format(stderr.decode('utf-8', errors='ignore')))
            return (False, None)

    except Exception as e:
        print("[!] Exception processing {}\n{}".format(idb_path, e))
        return (False, None)


def collect_idb_files(idbs_folder):
    """
    Collect all IDB files to process.

    Args:
        idbs_folder: Path to the IDB folder

    Returns:
        list: [(idb_path, rel_idb_path, csv_filename), ...]
    """
    idb_files = []

    for root, _, files in walk(idbs_folder):
        for f_name in files:
            if (not f_name.endswith(".i64")) and \
                    (not f_name.endswith(".idb")):
                continue

            idb_path = join(root, f_name)

            if not isfile(idb_path):
                print("[!] Warning: {} not exists".format(idb_path))
                continue

            # Compute relative path
            rel_idb_path = relpath(
                join(getcwd(), root, f_name),  # Absolute path to the IDB
                REPO_PATH)  # Absolute path to the repo folder

            # Build CSV filename from IDB basename without extension
            base_name = splitext(basename(f_name))[0]
            csv_filename = "{}.csv".format(base_name)

            idb_files.append((idb_path, rel_idb_path, csv_filename))

    return idb_files


def merge_csv_files(csvs_folder, output_csv):
    """
    Merge all CSV files into one file.

    Args:
        csvs_folder: Path to the CSV folder
        output_csv: Path to the merged output CSV

    Returns:
        int: Number of CSV files merged
    """
    print("\n[*] Merging CSV files...")

    csv_files = glob.glob(join(csvs_folder, "*.csv"))

    if not csv_files:
        print("[!] No CSV files found to merge")
        return 0

    print("[*] Found {} CSV files to merge".format(len(csv_files)))

    # Read and merge all CSV files
    df_list = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            df_list.append(df)
            print("[√] Read: {}".format(basename(csv_file)))
        except Exception as e:
            print("[!] Error reading {}: {}".format(basename(csv_file), e))

    if df_list:
        # Concatenate all DataFrames
        merged_df = pd.concat(df_list, ignore_index=True)

        # Save the merged CSV
        merged_df.to_csv(output_csv, index=False)
        print("[√] Merged CSV saved to: {}".format(output_csv))
        print("[*] Total rows: {}".format(len(merged_df)))

        return len(csv_files)
    else:
        print("[!] No valid CSV files to merge")
        return 0


@click.command()
@click.option("-i", "--idbs-folder", required=True,
              help="Path to the IDBs folder")
@click.option("-o", "--output-csv", required=True,
              help="Path to the final merged output CSV file")
@click.option("-w", "--workers", default=None, type=int,
              help="Number of worker processes (default: auto)")
@click.option("--keep-individual", is_flag=True,
              help="Keep individual CSV files after merging")
def main(idbs_folder, output_csv, workers, keep_individual):
    """Call IDA_flowchart.py IDA script using multiprocessing."""
    try:
        if not isfile(IDA_PATH):
            print("[!] Error: IDA_PATH:{} not valid".format(IDA_PATH))
            print("Use 'export IDA_PATH=/full/path/to/idat64'")
            return

        # Create the csvs folder
        if not exists(CSVS_FOLDER):
            makedirs(CSVS_FOLDER)
            print("[*] Created folder: {}".format(CSVS_FOLDER))

        print("\n" + "="*80)
        print("[*] IDBs folder: {}".format(idbs_folder))
        print("[*] CSVs folder: {}".format(CSVS_FOLDER))
        print("[*] Final output CSV: {}".format(output_csv))
        print("="*80 + "\n")

        # Collect all IDB files
        print("[*] Collecting IDB files...")
        idb_files = collect_idb_files(idbs_folder)
        total_files = len(idb_files)

        print("[*] Total IDB files to process: {}".format(total_files))

        if total_files == 0:
            print("[*] No IDB files found")
            return

        print("[*] Using {} worker processes".format(workers))

        # Create the worker function
        worker_func = partial(
            process_idb,
            ida_path=IDA_PATH,
            ida_plugin=IDA_PLUGIN,
            csvs_folder=CSVS_FOLDER,
            log_path=LOG_PATH
        )

        # Process with a process pool
        start_time = time.time()

        with Pool(processes=workers) as pool:
            results = pool.map(worker_func, idb_files)

        # Aggregate results
        success_cnt = sum(1 for success, _ in results if success)
        error_cnt = len(results) - success_cnt
        elapsed_time = time.time() - start_time

        print("\n" + "="*80)
        print("[*] IDB Processing completed!")
        print("[√] IDBs successfully processed: {}".format(success_cnt))
        print("[!] IDBs with errors: {}".format(error_cnt))
        print("[*] Total time: {:.2f} seconds".format(elapsed_time))
        print("[*] Average time per file: {:.2f} seconds".format(
            elapsed_time / total_files if total_files > 0 else 0))
        print("="*80 + "\n")

        # Merge all CSV files
        if success_cnt > 0:
            merged_count = merge_csv_files(CSVS_FOLDER, output_csv)

            # Remove the csvs folder if individual CSVs are not kept
            if not keep_individual and merged_count > 0:
                import shutil
                print("\n[*] Cleaning up individual CSV files...")
                shutil.rmtree(CSVS_FOLDER)
                print("[√] Removed folder: {}".format(CSVS_FOLDER))

        print("\n[*] All done!")

    except Exception as e:
        print("[!] Exception in cli_flowchart\n{}".format(e))


if __name__ == '__main__':
    main()