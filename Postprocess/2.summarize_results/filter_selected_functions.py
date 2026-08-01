import csv
import json
import os

def filter_json_by_csv(csv_file, json_file, output_file):
    print(f"Loading CSV from {csv_file}...")

    # 1. Lookup table: { idb_path: set(start_ea_int) }
    valid_functions = {}

    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                path = row['idb_path']
                fva = row['fva']

                try:
                    # CSV addresses are hex strings (e.g. 0x11a4178) -> int
                    fva = int(fva, 16)

                    if path not in valid_functions:
                        valid_functions[path] = set()
                    valid_functions[path].add(fva)
                except ValueError:
                    print(f"Skipping invalid address: {fva} in {path}")
                    continue
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_file}")
        return

    print(f"Loaded {len(valid_functions)} files from CSV.")

    # 2. Load and filter JSON
    print(f"Loading JSON from {json_file}...")
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: JSON file not found at {json_file}")
        return
    except json.JSONDecodeError:
        print(f"Error: Failed to decode JSON from {json_file}")
        return

    filtered_data = {}
    kept_count = 0
    total_count = 0

    for idb_path, addresses in data.items():
        if idb_path in valid_functions:
            valid_set = valid_functions[idb_path]

            # Filter address list
            kept_addresses = []
            for addr in addresses:
                total_count += 1
                # JSON addresses are usually decimal ints
                if addr in valid_set:
                    kept_addresses.append(addr)
                    kept_count += 1

            if kept_addresses:
                filtered_data[idb_path] = kept_addresses
        else:
            # Whether to keep files absent from CSV depends on policy.
            # Here: keep only files present in CSV.
            pass

    # 3. Save result
    print(f"Filtering complete. Kept {kept_count}/{total_count} functions.")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, indent=4)

    print(f"Filtered JSON saved to {output_file}")

if __name__ == "__main__":
    import sys

    # CLI: CSV path
    csv_path = sys.argv[1]

    # CLI: input JSON path
    input_json_path = sys.argv[2]

    # CLI: output JSON path
    output_json_path = sys.argv[3]

    # Create the input JSON file first if missing
    if not os.path.exists(input_json_path):
        print(f"Please save your JSON content to: {input_json_path}")
    else:
        filter_json_by_csv(csv_path, input_json_path, output_json_path)