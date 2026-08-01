import re
import sys

def parse_histogram_to_array(text):
    """
    Convert histogram text to a Python list
    """
    lines = text.strip().split('\n')
    counts = []

    for line in lines:
        # Match | count | table cells
        match = re.search(r'\|\s*(\d+)\s*\|', line)
        if match:
            count = int(match.group(1))
            counts.append(count)

    return counts

def main():
    print("=" * 60)
    print("Histogram to Python array tool (REPL mode)")
    print("=" * 60)
    print("Instructions:")
    print("  1. Paste histogram rows (multi-line OK)")
    print("  2. Blank line ends input")
    print("  3. Type quit or exit to leave")
    print("=" * 60)
    print()

    while True:
        print("Paste histogram data (blank line to finish):")
        lines = []

        # Read until blank line
        while True:
            try:
                line = input()
                if not line.strip():  # blank line ends input
                    break
                if line.strip().lower() in ['quit', 'exit']:
                    print("\nGoodbye!")
                    return
                lines.append(line)
            except EOFError:
                print("\nGoodbye!")
                return

        if not lines:
            continue

        # Join lines
        text = '\n'.join(lines)

        # Parse to list
        try:
            result = parse_histogram_to_array(text)

            if result:
                print("\n" + "=" * 60)
                print("✅ Conversion succeeded!")
                print("=" * 60)
                print("Python list:")
                print(result)
                print("\nCopy-paste form:")
                print(f"data = {result}")
                print("=" * 60)
            else:
                print("\n⚠️  Warning: no data extracted; check input format")
        except Exception as e:
            print(f"\n❌ Error: {e}")

        print()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted. Goodbye!")
        sys.exit(0)