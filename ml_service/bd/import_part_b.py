"""Import the Part B catalog and its saved evaluations into PostgreSQL."""

import argparse
from pathlib import Path

from bd.import_experiments import upsert_experiments
from utils.part_b_catalog import RESULTS, catalog_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=RESULTS, help="Part B results.csv (not historical results)")
    args = parser.parse_args()
    rows = catalog_rows(args.csv)
    upsert_experiments(rows)
    print(f"Imported {len(rows)} Part B experiments.")


if __name__ == "__main__":
    main()
