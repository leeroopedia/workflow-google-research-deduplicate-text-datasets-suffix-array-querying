#!/usr/bin/env python3
"""
Step 2: Build a suffix array index for a serialized dataset.

Constructs a suffix array for the flat binary data file produced in Step 1.
The suffix array enables O(log N) substring lookups and only needs to be
built once -- it can be queried unlimited times afterward.

Usage:
    python scripts/build_suffix_array.py --data_path data/wikitext.test

    # With custom Rust binary path
    python scripts/build_suffix_array.py --data_path data/wikitext.test \
        --rust_binary rust_cli/target/release/dedup_dataset

    # With custom parallelism
    python scripts/build_suffix_array.py --data_path data/wikitext.test \
        --merge_threads 16

Prerequisites:
    Build the Rust CLI first:
        cd rust_cli && cargo build --release
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data_path", type=str, required=True, help="Path to the flat binary data file from Step 1")
    parser.add_argument(
        "--rust_binary", type=str, default="rust_cli/target/release/dedup_dataset",
        help="Path to the compiled dedup_dataset Rust binary",
    )
    parser.add_argument("--chunk_overlap", type=int, default=100000, help="Overlap bytes between chunks")
    parser.add_argument("--merge_threads", type=int, default=None, help="Number of merge threads (default: CPU count)")
    parser.add_argument("--tmp_dir", type=str, default="tmp", help="Temporary directory for intermediate files")
    args = parser.parse_args()

    from src.indexing.suffix_array_builder import build_suffix_array

    table_path = build_suffix_array(
        data_path=args.data_path,
        rust_binary=args.rust_binary,
        chunk_overlap=args.chunk_overlap,
        merge_threads=args.merge_threads,
        tmp_dir=args.tmp_dir,
    )

    logger.info("Suffix array built: %s", table_path)
    logger.info("Proceed to Step 3: python scripts/query.py --data_path %s --query 'your search string'", args.data_path)


if __name__ == "__main__":
    main()
