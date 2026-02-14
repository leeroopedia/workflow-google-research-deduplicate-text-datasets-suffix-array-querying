"""
Load and serialize a HuggingFace dataset into a flat binary file.

The flat binary format concatenates all text examples with unique separator
tokens between them. An accompanying `.size` file stores cumulative byte
offsets so individual examples can be recovered later.

This format is required as input for suffix array construction.
"""

import logging
import os
import struct
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# File extension mapping for local file-based datasets
_FILE_EXTENSIONS = {"text": "txt", "json": "jsonl", "csv": "csv"}


class _UIDCounter:
    """Thread-safe UID counter for generating unique separator tokens."""

    def __init__(self) -> None:
        self._uid = 0

    def next_separator(self, pre_sep: bytes = b"\xff\xff", post_sep: bytes = b"") -> bytes:
        """Generate a unique separator token with an embedded UID."""
        self._uid += 1
        return pre_sep + struct.pack("<I", self._uid) + post_sep


def load_huggingface_dataset(
    name: str,
    split: str,
    save_dir: str,
    subset: Optional[str] = None,
    data_dir: Optional[str] = None,
    tokenize: bool = False,
    tokenizer_name: str = "gpt2",
    text_feature_key: str = "text",
    num_workers: Optional[int] = None,
    pre_separator: bytes = b"\xff\xff",
    post_separator: bytes = b"",
) -> Path:
    """Load a HuggingFace dataset and serialize it to a flat binary file.

    Args:
        name: Dataset name (e.g., "wikitext", "c4") or file type ("text", "json", "csv").
        split: Dataset split (e.g., "train", "test").
        save_dir: Output directory for the serialized binary file.
        subset: Dataset subset/configuration (e.g., "wikitext-103-raw-v1").
        data_dir: Path to local data files (required for file-based datasets).
        tokenize: If True, tokenize text to uint16 token IDs before serializing.
        tokenizer_name: Tokenizer to use ("gpt2" or "t5"). Only used if tokenize=True.
        text_feature_key: Key in the dataset dict containing the text field.
        num_workers: Number of workers for parallel tokenization. None = auto.
        pre_separator: Bytes prepended to each example separator.
        post_separator: Bytes appended to each example separator.

    Returns:
        Path to the output binary file.
    """
    import datasets
    from tqdm import tqdm

    logger.info("Loading HuggingFace dataset: name=%s, subset=%s, split=%s", name, subset, split)

    # Load from local files or from the Hub
    if name in _FILE_EXTENSIONS:
        if data_dir is None:
            raise ValueError(f"data_dir is required for file-based dataset type '{name}'")
        import glob
        data_files = glob.glob(f"{data_dir}/*.{_FILE_EXTENSIONS[name]}")
        if not data_files:
            raise FileNotFoundError(f"No {_FILE_EXTENSIONS[name]} files found in {data_dir}")
        ds = datasets.load_dataset(name, subset, data_files=data_files, split=split)
    else:
        ds = datasets.load_dataset(name, subset, split=split)

    if not isinstance(ds, datasets.Dataset):
        raise TypeError(
            f"Expected a datasets.Dataset but got {type(ds).__name__}. "
            "This may be a DatasetDict. Try specifying the --split argument."
        )

    logger.info("Dataset loaded: %d examples", len(ds))

    # Optional tokenization
    tokenizer = None
    key = text_feature_key
    if tokenize:
        tokenizer = _load_tokenizer(tokenizer_name)

        def tokenize_to_bytes(examples: dict) -> dict:
            tokenized = tokenizer(examples[text_feature_key])
            tokenized["input_ids"] = [
                np.array(ids, dtype=np.uint16).view(np.uint8).tobytes()
                for ids in tokenized["input_ids"]
            ]
            return tokenized

        ds = ds.map(tokenize_to_bytes, batched=True, num_proc=num_workers)
        key = "input_ids"

    # Serialize to flat binary
    os.makedirs(save_dir, exist_ok=True)
    output_path = Path(save_dir) / f"{name}.{split}"
    size_path = Path(save_dir) / f"{name}.{split}.size"

    uid_counter = _UIDCounter()
    sizes = [0]

    logger.info("Serializing to %s", output_path)
    with open(output_path, "wb") as fout:
        for example in tqdm(ds, desc="Serializing"):
            text_bytes = example[key] if tokenize else example[key].encode("utf-8")
            separator = uid_counter.next_separator(pre_separator, post_separator)
            record = separator + text_bytes
            fout.write(record)
            sizes.append(sizes[-1] + len(record))

    # Write cumulative size offsets
    with open(size_path, "wb") as fsize:
        fsize.write(np.array(sizes, dtype=np.uint64).tobytes())

    logger.info("Serialization complete: %s (%d bytes, %d examples)", output_path, sizes[-1], len(sizes) - 1)
    return output_path


def _load_tokenizer(tokenizer_name: str):
    """Load a HuggingFace tokenizer by name."""
    if tokenizer_name == "gpt2":
        from transformers import GPT2Tokenizer
        return GPT2Tokenizer.from_pretrained("gpt2")
    elif tokenizer_name == "t5":
        from transformers import T5Tokenizer
        return T5Tokenizer.from_pretrained("t5-small")
    else:
        raise ValueError(f"Unsupported tokenizer: {tokenizer_name}. Choose 'gpt2' or 't5'.")
