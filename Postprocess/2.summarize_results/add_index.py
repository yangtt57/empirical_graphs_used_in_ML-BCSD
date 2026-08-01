#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Add row index to CSV files
This script adds a row index column to all CSV files in a directory
"""

import os
import sys
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def add_index_to_csv(csv_path, backup=True, inplace=False):
    """
    Add row index to a CSV file

    Args:
        csv_path: Path to the CSV file
        backup: Whether to create a backup of the original file
        inplace: Whether to modify the file in-place or create a new file

    Returns:
        True if successful, False otherwise
    """
    try:
        # Read CSV without index
        df = pd.read_csv(csv_path)

        # Check if file already has an unnamed index column
        if df.columns[0] == 'Unnamed: 0' or (len(df.columns) > 0 and df.columns[0] == ''):
            print(f"  ⚠ Skipping {csv_path} (already has index)")
            return False

        # Create backup if requested
        if backup:
            backup_path = str(csv_path) + '.backup'
            if not os.path.exists(backup_path):
                df.to_csv(backup_path, index=False)
                print(f"  📦 Backup created: {backup_path}")

        # Save with index
        if inplace:
            output_path = csv_path
        else:
            output_path = str(csv_path).replace('.csv', '_indexed.csv')

        df.to_csv(output_path, index=True)
        print(f"  ✅ Processed: {csv_path} -> {output_path}")

        return True

    except Exception as e:
        print(f"  ❌ Error processing {csv_path}: {e}")
        return False


def process_directory(directory, pattern="*.csv", backup=True, inplace=False, recursive=True):
    """
    Process all CSV files in a directory

    Args:
        directory: Directory path
        pattern: File pattern to match (default: "*.csv")
        backup: Whether to create backups
        inplace: Whether to modify files in-place
        recursive: Whether to search subdirectories
    """
    directory = Path(directory)

    if not directory.exists():
        print(f"❌ Directory does not exist: {directory}")
        return

    # Find all CSV files
    if recursive:
        csv_files = list(directory.rglob(pattern))
    else:
        csv_files = list(directory.glob(pattern))

    if not csv_files:
        print(f"⚠ No CSV files found in {directory}")
        return

    print(f"📂 Found {len(csv_files)} CSV files")
    print(f"🔧 Settings: backup={backup}, inplace={inplace}, recursive={recursive}\n")

    # Process files
    success_count = 0
    skip_count = 0
    error_count = 0

    for csv_file in tqdm(csv_files, desc="Processing CSV files"):
        result = add_index_to_csv(csv_file, backup=backup, inplace=inplace)
        if result is True:
            success_count += 1
        elif result is False:
            skip_count += 1
        else:
            error_count += 1

    # Summary
    print(f"\n{'='*60}")
    print(f"📊 Summary:")
    print(f"  ✅ Successfully processed: {success_count}")
    print(f"  ⚠  Skipped (already indexed): {skip_count}")
    print(f"  ❌ Errors: {error_count}")
    print(f"  📁 Total files: {len(csv_files)}")
    print(f"{'='*60}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python add_index_to_csv.py <directory> [options]")
        print("\nOptions:")
        print("  --no-backup      Don't create backup files")
        print("  --inplace        Modify files in-place (default: create new files)")
        print("  --no-recursive   Don't search subdirectories")
        print("  --pattern PATTERN  File pattern to match (default: *.csv)")
        print("\nExamples:")
        print("  python add_index_to_csv.py ./data")
        print("  python add_index_to_csv.py ./data --inplace --no-backup")
        print("  python add_index_to_csv.py ./data --pattern 'pos-*.csv'")
        sys.exit(1)

    directory = sys.argv[1]

    # Parse options
    backup = '--no-backup' not in sys.argv
    inplace = '--inplace' in sys.argv
    recursive = '--no-recursive' not in sys.argv

    # Parse pattern
    pattern = "*.csv"
    if '--pattern' in sys.argv:
        idx = sys.argv.index('--pattern')
        if idx + 1 < len(sys.argv):
            pattern = sys.argv[idx + 1]

    # Confirm if inplace without backup
    if inplace and not backup:
        response = input("⚠️  You are about to modify files in-place without backup. Continue? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("❌ Aborted")
            sys.exit(0)

    process_directory(directory, pattern=pattern, backup=backup, inplace=inplace, recursive=recursive)


if __name__ == "__main__":
    main()