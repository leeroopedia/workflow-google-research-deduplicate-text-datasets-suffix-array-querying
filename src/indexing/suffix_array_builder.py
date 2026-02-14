"""
Parallel suffix array construction orchestrator.

This module coordinates the construction of a suffix array for a flat binary
data file. It works by:

1. Splitting the file into overlapping chunks
2. Building a suffix array for each chunk in parallel (via the Rust CLI)
3. Merging the chunk suffix arrays into a single global suffix array

The suffix array enables O(log N) substring lookups on the dataset.
"""

import logging
import math
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Overlap between adjacent chunks to handle boundary-spanning suffixes.
# Must match HACKSIZE in the Rust CLI.
DEFAULT_CHUNK_OVERLAP = 100000


def build_suffix_array(
    data_path: str,
    rust_binary: str = "rust_cli/target/release/dedup_dataset",
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    merge_threads: Optional[int] = None,
    tmp_dir: str = "tmp",
) -> Path:
    """Build a suffix array for the given data file.

    This orchestrates parallel construction by shelling out to the Rust
    ``dedup_dataset`` CLI for the compute-intensive parts (SA-IS algorithm,
    merging).

    Args:
        data_path: Path to the flat binary data file.
        rust_binary: Path to the compiled ``dedup_dataset`` Rust binary.
        chunk_overlap: Overlap bytes between chunks (must match Rust HACKSIZE).
        merge_threads: Number of threads for the merge step. None = CPU count.
        tmp_dir: Directory for intermediate merge files.

    Returns:
        Path to the suffix array file (``<data_path>.table.bin``).

    Raises:
        FileNotFoundError: If data_path or rust_binary does not exist.
        RuntimeError: If suffix array construction or merging fails.
    """
    data_path = Path(data_path)
    rust_binary = Path(rust_binary)

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    if not rust_binary.exists():
        raise FileNotFoundError(
            f"Rust binary not found at {rust_binary}. "
            "Build it with: cd rust_cli && cargo build --release"
        )

    data_size = data_path.stat().st_size
    if merge_threads is None:
        merge_threads = mp.cpu_count()

    logger.info("Building suffix array for %s (%d bytes)", data_path, data_size)

    # Determine parallelism based on file size
    if data_size > 10e9:
        total_jobs = 100
        jobs_at_once = 20
    elif data_size > 1e9:
        total_jobs = 96
        jobs_at_once = 96
    elif data_size > 10e6:
        total_jobs = 4
        jobs_at_once = 4
    else:
        total_jobs = 1
        jobs_at_once = 1

    chunk_size = data_size // total_jobs

    # Step 1: Build suffix array parts in parallel
    logger.info("Building %d suffix array parts (parallelism=%d)", total_jobs, jobs_at_once)
    parts = []
    for job_start in range(0, total_jobs, jobs_at_once):
        processes = []
        for i in range(job_start, min(job_start + jobs_at_once, total_jobs)):
            start_byte = i * chunk_size
            end_byte = min((i + 1) * chunk_size + chunk_overlap, data_size)
            parts.append((start_byte, end_byte))

            cmd = [
                str(rust_binary), "make-part",
                "--data-file", str(data_path),
                "--start-byte", str(start_byte),
                "--end-byte", str(end_byte),
            ]
            logger.debug("Running: %s", " ".join(cmd))
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            processes.append(proc)

            if end_byte == data_size:
                break

        # Wait for this batch
        for proc in processes:
            stdout, stderr = proc.communicate()
            if proc.returncode != 0:
                logger.error("make-part failed: %s", stderr.decode())
                raise RuntimeError(f"make-part failed with return code {proc.returncode}")

    # Step 2: Verify all parts were created correctly
    logger.info("Verifying %d suffix array parts", len(parts))
    part_files = []
    for start_byte, end_byte in parts:
        part_file = f"{data_path}.part.{start_byte}-{end_byte}"
        table_file = f"{part_file}.table.bin"

        if not os.path.exists(part_file) or not os.path.exists(table_file):
            raise RuntimeError(f"Missing part file: {part_file} or {table_file}")

        part_size = os.path.getsize(part_file)
        table_size = os.path.getsize(table_file)
        expected_width = math.ceil(math.log2(part_size) / 8) if part_size > 0 else 1

        if table_size == 0 or part_size * expected_width != table_size:
            raise RuntimeError(
                f"Part file size mismatch: {part_file} "
                f"(data={part_size}, table={table_size}, expected_width={expected_width})"
            )

        part_files.append(part_file)

    # Step 3: Merge suffix array parts
    logger.info("Merging %d suffix array parts with %d threads", len(part_files), merge_threads)
    os.makedirs(tmp_dir, exist_ok=True)

    # Clean up any previous merge output
    for f in Path(tmp_dir).glob("out.table.bin.*"):
        f.unlink()

    merge_cmd = [
        str(rust_binary), "merge",
        "--output-file", os.path.join(tmp_dir, "out.table.bin"),
        "--num-threads", str(merge_threads),
    ]
    for pf in part_files:
        merge_cmd.extend(["--suffix-path", pf])

    logger.debug("Running merge: %s", " ".join(merge_cmd))
    result = subprocess.run(merge_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("Merge failed: %s", result.stderr)
        raise RuntimeError(
            f"Merge failed (return code {result.returncode}). "
            "Ensure you ran: ulimit -Sn 100000"
        )

    # Concatenate merge output parts
    logger.info("Concatenating merge output parts")
    merge_parts = sorted(Path(tmp_dir).glob("out.table.bin.*"))
    output_table = Path(tmp_dir) / "out.table.bin"
    with open(output_table, "wb") as fout:
        for part in merge_parts:
            with open(part, "rb") as fin:
                while True:
                    chunk = fin.read(64 * 1024 * 1024)  # 64MB chunks
                    if not chunk:
                        break
                    fout.write(chunk)

    # Move to final location
    final_table = Path(f"{data_path}.table.bin")
    output_table.rename(final_table)

    # Validate
    if not final_table.exists():
        raise RuntimeError("Failed to create suffix array table")

    table_size = final_table.stat().st_size
    if table_size % data_size != 0:
        raise RuntimeError(
            f"Suffix array size ({table_size}) is not a multiple of data size ({data_size})"
        )

    logger.info(
        "Suffix array built successfully: %s (%d bytes, width=%d)",
        final_table, table_size, table_size // data_size,
    )
    return final_table
