#!/usr/bin/env python3
import os
import json
import glob
import argparse
from pathlib import Path

CODE_ROOT = Path(
    os.environ.get("MLBCSD_CODE_ROOT", Path(__file__).resolve().parents[3])
).expanduser()
DEFAULT_INPUT_DIR = (
    CODE_ROOT
    / "Postprocess"
    / "1.generate_testing"
    / "configures"
    / "microcode_nofeat"
)

def process_json_files(input_dir, output_dir, target):
    """
    Reads all JSON files in the input directory, modifies a specific key,
    and saves the new JSON files to the specified output directory.
    """
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory '{output_dir}' is ready.")

    # Construct the search path for JSON files in the input directory
    search_path = os.path.join(input_dir, '*.json')
    json_files = glob.glob(search_path)
    if not json_files:
        print(f"No .json files found in the directory '{input_dir}'.")
        return

    print(f"Found {len(json_files)} JSON files in '{input_dir}' to process.")

    for file_path in json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if 'DATASET_INFO_CSV' in data and isinstance(data['DATASET_INFO_CSV'], str):
                original_csv_path = data['DATASET_INFO_CSV']
                new_csv_path = original_csv_path.replace("acfg_microcode_nofeat", target)
                data['DATASET_INFO_CSV'] = new_csv_path
            else:
                print(f"Warning: 'DATASET_INFO_CSV' key not found or not a string in {file_path}. Skipping modification.")

            # Construct the output file path
            output_file_path = os.path.join(output_dir, os.path.basename(file_path))

            # Write the modified data to the new file
            with open(output_file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4)

            print(f"Successfully processed '{file_path}' -> '{output_file_path}'")

        except json.JSONDecodeError:
            print(f"Error: Could not decode JSON from {file_path}. Skipping.")
        except Exception as e:
            print(f"An unexpected error occurred while processing {file_path}: {e}")

def main():
    """
    Main function to parse arguments and run the script.
    """
    parser = argparse.ArgumentParser(
        description="Generate new JSON configuration files with a modified DATASET_INFO_CSV path."
    )
    parser.add_argument(
        '--input-dir',
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing the source JSON configuration files."
    )
    parser.add_argument(
        '--output_dir',
        type=Path,
        required=True,
        help="The directory where the new JSON files will be saved."
    )
    parser.add_argument(
        '--type',
        type=str,
        required=True,
        help="xxx."
    )
    args = parser.parse_args()

    process_json_files(args.input_dir, args.output_dir, args.type)

if __name__ == '__main__':
    main()
