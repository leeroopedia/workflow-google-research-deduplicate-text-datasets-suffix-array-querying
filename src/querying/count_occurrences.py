"""
Count occurrences of a substring in a dataset using suffix array binary search.

Given a data file and its pre-built suffix array, this module performs O(log N)
lookups to count how many times a query string appears in the dataset. It wraps
the Rust ``dedup_dataset count-occurrences`` CLI command.

Optionally, queries can be tokenized first (GPT-2, T5, or tiktoken) to search
within a tokenized dataset.
"""

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def count_occurrences(
    data_path: str,
    query: Optional[str] = None,
    query_file: Optional[str] = None,
    rust_binary: str = "rust_cli/target/release/dedup_dataset",
    tokenize: bool = False,
    tokenizer_name: str = "gpt2",
    print_location: bool = False,
    load_disk: bool = False,
) -> str:
    """Count how many times a query string appears in the indexed dataset.

    Uses binary search on the suffix array for O(log N * query_length) lookup.

    Args:
        data_path: Path to the data file (suffix array at ``<path>.table.bin``).
        query: Query string to search for. Mutually exclusive with query_file.
        query_file: Path to a file containing the query. Mutually exclusive with query.
        rust_binary: Path to the compiled ``dedup_dataset`` Rust binary.
        tokenize: If True, tokenize the query before searching.
        tokenizer_name: Tokenizer to use ("gpt2", "t5", or "tiktoken").
        print_location: If True, also print the byte offset of the first match.
        load_disk: If True, use memory-mapped I/O for the suffix array
            instead of loading it entirely into RAM.

    Returns:
        The output from the Rust CLI containing the occurrence count.

    Raises:
        ValueError: If neither query nor query_file is provided, or both are.
        FileNotFoundError: If required files are missing.
    """
    if (query is None) == (query_file is None):
        raise ValueError("Provide exactly one of 'query' or 'query_file'.")

    data_path = Path(data_path)
    rust_binary = Path(rust_binary)

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    if not Path(f"{data_path}.table.bin").exists():
        raise FileNotFoundError(
            f"Suffix array not found: {data_path}.table.bin. "
            "Run the indexing step first."
        )
    if not rust_binary.exists():
        raise FileNotFoundError(
            f"Rust binary not found at {rust_binary}. "
            "Build it with: cd rust_cli && cargo build --release"
        )

    # Prepare query bytes
    if query is not None:
        query_bytes = _encode_query(query, tokenize, tokenizer_name)
    else:
        query_file_path = Path(query_file)
        if not query_file_path.exists():
            raise FileNotFoundError(f"Query file not found: {query_file}")
        if tokenize:
            text = query_file_path.read_text(encoding="utf-8")
            query_bytes = _encode_query(text, tokenize=True, tokenizer_name=tokenizer_name)
        else:
            query_bytes = query_file_path.read_bytes()

    # Write query to a temp file for the Rust CLI
    with tempfile.NamedTemporaryFile(delete=False, suffix=".query") as tmp:
        tmp.write(query_bytes)
        tmp_query_path = tmp.name

    try:
        cmd = [
            str(rust_binary), "count-occurrences",
            "--data-file", str(data_path),
            "--query-file", tmp_query_path,
        ]
        if print_location:
            cmd.append("--print-location")
        if load_disk:
            cmd.append("--load-disk")

        logger.debug("Running: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error("count-occurrences failed: %s", result.stderr)
            raise RuntimeError(f"count-occurrences failed: {result.stderr}")

        output = result.stdout.strip()
        logger.info("Query result: %s", output)
        return output
    finally:
        os.unlink(tmp_query_path)


def _encode_query(query: str, tokenize: bool, tokenizer_name: str) -> bytes:
    """Encode a query string to bytes, optionally tokenizing first.

    Args:
        query: The query string.
        tokenize: Whether to tokenize the query.
        tokenizer_name: Which tokenizer to use.

    Returns:
        The query as bytes (raw UTF-8 or tokenized uint16 byte representation).
    """
    if not tokenize:
        return query.encode("utf-8")

    if tokenizer_name == "gpt2":
        from transformers import GPT2Tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        token_ids = tokenizer.encode(query)
    elif tokenizer_name == "t5":
        from transformers import T5Tokenizer
        tokenizer = T5Tokenizer.from_pretrained("t5-small")
        token_ids = tokenizer.encode(query)
    elif tokenizer_name == "tiktoken":
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        token_ids = enc.encode(query)
    else:
        raise ValueError(f"Unsupported tokenizer: {tokenizer_name}")

    return np.array(token_ids, dtype=np.uint16).view(np.uint8).tobytes()
