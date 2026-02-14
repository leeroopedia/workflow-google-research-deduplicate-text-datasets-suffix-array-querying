# Rust CLI: dedup_dataset

This directory contains the Rust implementation of the suffix array
construction and querying engine. It is compiled from the
[google-research/deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets)
project.

## Building

```bash
cd rust_cli
cargo build --release
```

The binary will be at `target/release/dedup_dataset`.

## Subcommands used by this workflow

- `make-part` -- Build a suffix array for a byte range of the data file
- `merge` -- Merge multiple partial suffix arrays into one
- `count-occurrences` -- Count occurrences of a query in the dataset

## Setup note

For large datasets, you may need to increase the file descriptor limit:

```bash
ulimit -Sn 100000
```
