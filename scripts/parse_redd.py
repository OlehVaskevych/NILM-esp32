from pathlib import Path

from ai.parsers.redd_parser import ReddNilmParser

def main():
    project_root = Path(__file__).resolve().parents[1]

    raw_root = project_root / 'data' / 'raw' / 'redd'
    processed_root = project_root / 'data' / 'processed'

    parser = ReddNilmParser(
        raw_root=str(raw_root),
        processed_root=str(processed_root),
    )

    parser.parse_all_houses()

if __name__ == "__main__":
    main()
