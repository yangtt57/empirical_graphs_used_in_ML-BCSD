import pandas as pd
import argparse
import os

def sample_functions(input_csv, output_csv, sample_size=10000, random_seed=42):
    """
    Randomly sample a fixed number of functions from a CSV

    Args:
        input_csv: input CSV path
        output_csv: output CSV path
        sample_size: sample count (default 10000)
        random_seed: RNG seed for reproducibility
    """
    print(f"Loading: {input_csv}")

    # Load CSV
    df = pd.read_csv(input_csv)
    total_count = len(df)

    print(f"Total functions: {total_count}")

    # Use all rows if fewer than sample_size
    if total_count <= sample_size:
        print(f"Warning: only {total_count} rows (< {sample_size}); using all data")
        sampled_df = df
    else:
        # Random sample
        sampled_df = df.sample(n=sample_size, random_state=random_seed)
        print(f"Sampled {sample_size} functions")

    # Save output
    sampled_df.to_csv(output_csv, index=False)
    print(f"Saved to: {output_csv}")

    # Summary
    print("\nSummary:")
    print(f"Original rows: {total_count}")
    print(f"Sampled rows: {len(sampled_df)}")
    print(f"Sample ratio: {len(sampled_df)/total_count*100:.2f}%")

    return sampled_df

def main():
    parser = argparse.ArgumentParser(description='Randomly sample functions from CSV')
    parser.add_argument('input', help='Input CSV file path')
    parser.add_argument('-o', '--output', help='Output CSV (default: input_sampled.csv)')
    parser.add_argument('-n', '--number', type=int, default=100, help='Sample size (default: 100)')
    parser.add_argument('-s', '--seed', type=int, default=42, help='Random seed (default: 42)')

    args = parser.parse_args()

    # Default output path from input name
    if args.output is None:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_sampled{ext}"

    sample_functions(args.input, args.output, args.number, args.seed)

if __name__ == "__main__":
    main()
