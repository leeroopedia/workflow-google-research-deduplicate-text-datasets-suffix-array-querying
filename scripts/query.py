#!/usr/bin/env python3
"""
Step 3: Query for substring occurrences in an indexed dataset.

Uses binary search on the suffix array to count how many times a given
query string appears in the dataset. Queries run in O(log N * query_length)
time -- milliseconds even on 100GB+ datasets.

Usage:
    # Simple text query
    python scripts/query.py --data_path data/wikitext.test \
        --query "the meaning of life"

    # Query from file
    python scripts/query.py --data_path data/wikitext.test \
        --query_file passage.txt

    # Tokenized query (if dataset was tokenized)
    python scripts/query.py --data_path data/wikitext.test \
        --query "hello world" --tokenize --tokenizer gpt2

    # Print byte location of first match
    python scripts/query.py --data_path data/wikitext.test \
        --query "test" --print_location

    # Memory-mapped mode for very large suffix arrays
    python scripts/query.py --data_path data/wikitext.test \
        --query "test" --load_disk

Prerequisites:
    - Completed Steps 1 and 2 (dataset serialized and suffix array built)
    - Rust CLI compiled: cd rust_cli && cargo build --release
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
    parser.add_argument("--data_path", type=str, required=True, help="Path to the data file (suffix array at <path>.table.bin)")
    query_group = parser.add_mutually_exclusive_group(required=True)
    query_group.add_argument("--query", type=str, help="Query string to search for")
    query_group.add_argument("--query_file", type=str, help="Path to file containing the query")
    parser.add_argument(
        "--rust_binary", type=str, default="rust_cli/target/release/dedup_dataset",
        help="Path to the compiled dedup_dataset Rust binary",
    )
    parser.add_argument("--tokenize", action="store_true", help="Tokenize query before searching")
    parser.add_argument("--tokenizer", type=str, default="gpt2", choices=["gpt2", "t5", "tiktoken"], help="Tokenizer for query encoding")
    parser.add_argument("--print_location", action="store_true", help="Print byte offset of first match")
    parser.add_argument("--load_disk", action="store_true", help="Use memory-mapped I/O for suffix array")
    args = parser.parse_args()

    from src.querying.count_occurrences import count_occurrences

    result = count_occurrences(
        data_path=args.data_path,
        query=args.query,
        query_file=args.query_file,
        rust_binary=args.rust_binary,
        tokenize=args.tokenize,
        tokenizer_name=args.tokenizer,
        print_location=args.print_location,
        load_disk=args.load_disk,
    )

    print(result)


if __name__ == "__main__":
    main()
