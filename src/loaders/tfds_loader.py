"""
Load and serialize a TensorFlow Datasets (TFDS) dataset into a flat binary file.

This is an alternative to the HuggingFace loader for users who prefer TFDS.
The output format is identical: a flat binary file with separator-delimited
examples and a companion `.size` file with cumulative byte offsets.
"""

import logging
import multiprocessing as mp
import os
import struct
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class _UIDCounter:
    """Thread-safe UID counter for generating unique separator tokens."""

    def __init__(self) -> None:
        self._uid = 0

    def next_separator(self, pre_sep: bytes = b"\xff\xff", post_sep: bytes = b"") -> bytes:
        self._uid += 1
        return pre_sep + struct.pack("<I", self._uid) + post_sep


def load_tfds_dataset(
    name: str,
    split: str,
    save_dir: str,
    data_dir: Optional[str] = None,
    tokenize: bool = False,
    tokenizer_name: str = "gpt2",
    pre_separator: bytes = b"\xff\xff",
    post_separator: bytes = b"",
) -> Path:
    """Load a TFDS dataset and serialize it to a flat binary file.

    Args:
        name: Dataset name (e.g., "wiki40b").
        split: Dataset split (e.g., "train", "test").
        save_dir: Output directory for the serialized binary file.
        data_dir: TFDS data directory. None uses the default.
        tokenize: If True, tokenize text to uint16 token IDs.
        tokenizer_name: Tokenizer to use ("gpt2" or "t5").
        pre_separator: Bytes prepended to each example separator.
        post_separator: Bytes appended to each example separator.

    Returns:
        Path to the output binary file.
    """
    import tensorflow_datasets as tfds
    import tensorflow as tf

    logger.info("Loading TFDS dataset: name=%s, split=%s, data_dir=%s", name, split, data_dir)

    ds = tfds.load(name, split=split, shuffle_files=False, batch_size=2**16, data_dir=data_dir)
    assert isinstance(ds, tf.data.Dataset), f"Expected tf.data.Dataset, got {type(ds)}"

    tokenizer = None
    if tokenize:
        tokenizer = _load_tokenizer(tokenizer_name)

    def tok(text_bytes: bytes) -> bytes:
        if tokenizer is not None:
            out = tokenizer.encode(text_bytes.decode("utf-8"))
            return np.array(out, dtype=np.uint16).view(np.uint8).tobytes()
        return text_bytes

    os.makedirs(save_dir, exist_ok=True)
    output_path = Path(save_dir) / f"{name}.{split}"
    size_path = Path(save_dir) / f"{name}.{split}.size"

    uid_counter = _UIDCounter()
    sizes = [0]

    logger.info("Serializing to %s", output_path)
    with open(output_path, "wb") as fout:
        with mp.get_context("fork").Pool(mp.cpu_count()) as pool:
            batch_idx = 0
            for batch in ds:
                logger.debug("Processing batch %d", batch_idx)
                texts = batch["text"].numpy()
                tokenized_texts = pool.map(tok, texts)

                for text_bytes in tokenized_texts:
                    separator = uid_counter.next_separator(pre_separator, post_separator)
                    record = separator + text_bytes
                    fout.write(record)
                    sizes.append(sizes[-1] + len(record))
                batch_idx += 1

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
