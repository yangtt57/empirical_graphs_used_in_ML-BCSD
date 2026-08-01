import pandas as pd
from io import StringIO

def process_csv_to_array(csv_content):
    """
    Process CSV content; extract mean normalized fidelity at thresholds 0.0, 0.1, ..., 1.0
    Return an 11-element array
    """
    try:
        # Load CSV
        df = pd.read_csv(StringIO(csv_content))

        # Filter target thresholds
        target_thresholds = [round(i * 0.1, 1) for i in range(11)]
        filtered_df = df[df['Threshold'].isin(target_thresholds)]
        filtered_df = filtered_df.sort_values('Threshold')

        # Extract mean normalized fidelity
        fidelity_array = [round(x, 3) for x in filtered_df['Avg_Normalized_Fidelity'].values.tolist()]

        return fidelity_array
    except Exception as e:
        print(f"Error: {e}")
        return None

def main():
    print("CSV to array tool")
    print("Paste CSV (with header); END to finish, QUIT to exit")
    print("-" * 60)

    while True:
        print("\nPaste CSV:")
        lines = []
        while True:
            line = input()
            if line.strip() == 'END':
                break
            if line.strip() == 'QUIT':
                print("Exiting")
                return
            lines.append(line)

        if not lines:
            print("No input; try again")
            continue

        csv_content = '\n'.join(lines)
        result = process_csv_to_array(csv_content)

        if result:
            print(f"\nResult array (length={len(result)}):")
            print(result)
            print("\nPython repr:")
            print(repr(result))

        print("\n" + "-" * 60)

if __name__ == "__main__":
    main()