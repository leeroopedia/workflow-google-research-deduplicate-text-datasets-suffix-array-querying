#!/usr/bin/env python3
"""
Step 1: Load and serialize a text dataset into flat binary format.

Supports both HuggingFace Datasets and TensorFlow Datasets as sources.
The output is a flat binary file with separator-delimited examples and a
companion .size file with cumulative byte offsets.

Usage:
    # HuggingFace dataset (recommended)
    python scripts/load_dataset.py --source huggingface --name wikitext \
        --subset wikitext-103-raw-v1 --split test --save_dir data/

    # TensorFlow Datasets
    python scripts/load_dataset.py --source tfds --name wiki40b \
        --split test --save_dir data/ --data_dir /path/to/tfds

    # With tokenization
    python scripts/load_dataset.py --source huggingface --name wikitext \
        --subset wikitext-103-raw-v1 --split test --save_dir data/ \
        --tokenize --tokenizer gpt2
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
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
    parser.add_argument(
        "--source", type=str, default="huggingface",
        choices=["huggingface", "tfds"],
        help="Dataset source: 'huggingface' (default) or 'tfds'",
    )
    parser.add_argument("--name", type=str, required=True, help="Dataset name (e.g., 'wikitext', 'wiki40b')")
    parser.add_argument("--subset", type=str, default=None, help="Dataset subset (e.g., 'wikitext-103-raw-v1')")
    parser.add_argument("--split", type=str, required=True, help="Dataset split (e.g., 'train', 'test')")
    parser.add_argument("--save_dir", type=str, required=True, help="Output directory for serialized data")
    parser.add_argument("--data_dir", type=str, default=None, help="Local data directory (required for tfds, optional for hf)")
    parser.add_argument("--tokenize", action="store_true", help="Tokenize text before serializing")
    parser.add_argument("--tokenizer", type=str, default="gpt2", choices=["gpt2", "t5"], help="Tokenizer to use")
    parser.add_argument("--text_feature_key", type=str, default="text", help="Text feature key in dataset")
    parser.add_argument("--num_workers", type=int, default=None, help="Number of parallel workers")
    args = parser.parse_args()

    if args.source == "huggingface":
        from src.loaders.huggingface_loader import load_huggingface_dataset

        output_path = load_huggingface_dataset(
            name=args.name,
            split=args.split,
            save_dir=args.save_dir,
            subset=args.subset,
            data_dir=args.data_dir,
            tokenize=args.tokenize,
            tokenizer_name=args.tokenizer,
            text_feature_key=args.text_feature_key,
            num_workers=args.num_workers,
        )
    elif args.source == "tfds":
        from src.loaders.tfds_loader import load_tfds_dataset

        output_path = load_tfds_dataset(
            name=args.name,
            split=args.split,
            save_dir=args.save_dir,
            data_dir=args.data_dir,
            tokenize=args.tokenize,
            tokenizer_name=args.tokenizer,
        )
    else:
        raise ValueError(f"Unknown source: {args.source}")

    logger.info("Dataset serialized to: %s", output_path)
    logger.info("Proceed to Step 2: python scripts/build_suffix_array.py --data_path %s", output_path)


if __name__ == "__main__":
    main()
