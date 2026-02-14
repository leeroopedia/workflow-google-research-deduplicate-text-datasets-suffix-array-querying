# Suffix Array Querying for Text Datasets

> Build a suffix array index over a text dataset and perform fast O(log N) substring occurrence queries using binary search.

## Overview

### What is this?

This workflow lets you index a text dataset once and then instantly count how many times any substring appears in it. It serializes the dataset into a flat binary format, constructs a suffix array (a sorted index of all suffixes), and then uses binary search to answer queries in milliseconds -- even on datasets exceeding 100 GB.

### Why use this?

Without a suffix array, counting substring occurrences in a large dataset requires a full linear scan for every query. For a 100 GB dataset, each query could take minutes. With a suffix array built once upfront, every subsequent query takes milliseconds regardless of dataset size. This is essential for auditing datasets at scale.

### When to use this?

Use this workflow when you need to run ad-hoc substring searches against a large text corpus. It is the right tool for small-to-moderate numbers of individual queries.

**Example use cases:**
- Check if a specific passage is memorized in a language model's training data
- Verify that deduplication successfully removed all copies of a substring
- Audit a dataset for specific content (PII, copyrighted text, benchmark contamination)
- Explore frequency of phrases or patterns across a large corpus

---

## Quick Start

### Prerequisites

- Python 3.10+
- Rust toolchain (for building the suffix array CLI)
- Sufficient disk space: the suffix array is typically 4-8x the dataset size

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-google-research-deduplicate-text-datasets-suffix-array-querying.git
cd workflow-google-research-deduplicate-text-datasets-suffix-array-querying
pip install -r requirements.txt
```

Build the Rust CLI:

```bash
cd rust_cli
cargo build --release
cd ..
```

> **Note:** The `rust_cli/src/main.rs` is a placeholder. Copy the full Rust source from [google-research/deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets) (`src/main.rs` and `src/table.rs`) into `rust_cli/src/` before building.

### Basic Usage

```bash
# Step 1: Serialize a dataset
python scripts/load_dataset.py \
    --source huggingface \
    --name wikitext \
    --subset wikitext-103-raw-v1 \
    --split test \
    --save_dir data/

# Step 2: Build the suffix array (one-time cost)
python scripts/build_suffix_array.py \
    --data_path data/wikitext.test

# Step 3: Query (instant, repeatable)
python scripts/query.py \
    --data_path data/wikitext.test \
    --query "the meaning of life"
```

Or run the entire pipeline at once:

```bash
bash scripts/run_pipeline.sh
```

---

## Project Structure

```
workflow-google-research-deduplicate-text-datasets-suffix-array-querying/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml            # Default pipeline parameters
├── src/
│   ├── __init__.py
│   ├── loaders/                # Step 1: Dataset loading & serialization
│   │   ├── __init__.py
│   │   ├── huggingface_loader.py   # HuggingFace Datasets loader
│   │   └── tfds_loader.py          # TensorFlow Datasets loader
│   ├── indexing/               # Step 2: Suffix array construction
│   │   ├── __init__.py
│   │   └── suffix_array_builder.py # Parallel build orchestrator
│   ├── querying/               # Step 3: Substring occurrence counting
│   │   ├── __init__.py
│   │   └── count_occurrences.py    # Query wrapper with tokenizer support
│   └── utils/
│       ├── __init__.py
│       └── config.py               # YAML config loader
├── scripts/                    # CLI entry points
│   ├── load_dataset.py         # Step 1 entry point
│   ├── build_suffix_array.py   # Step 2 entry point
│   ├── query.py                # Step 3 entry point
│   └── run_pipeline.sh         # End-to-end pipeline script
├── rust_cli/                   # Rust suffix array engine
│   ├── Cargo.toml
│   ├── README.md
│   └── src/
│       └── main.rs             # Placeholder (see setup note above)
├── tests/
│   ├── __init__.py
│   └── test_loaders.py
└── .gitignore
```

**Why this structure?** The workflow is a 3-step data processing pipeline (load, index, query), so the source code is organized by pipeline stage under `src/`. Each stage is independently importable and testable. The compute-intensive suffix array engine lives in `rust_cli/` as a separate Cargo project, called from Python via subprocess. Entry-point scripts in `scripts/` provide the CLI interface.

---

## Configuration

Pipeline defaults are in `config/default.yaml`. Override any parameter via command-line arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--source` | Dataset source (`huggingface` or `tfds`) | `huggingface` |
| `--name` | Dataset name (e.g., `wikitext`, `c4`) | Required |
| `--split` | Dataset split (`train`, `test`, etc.) | Required |
| `--tokenize` | Tokenize text before serializing/querying | `false` |
| `--tokenizer` | Tokenizer choice (`gpt2`, `t5`, `tiktoken`) | `gpt2` |
| `--print_location` | Print byte offset of first match | `false` |
| `--load_disk` | Memory-map suffix array instead of loading to RAM | `false` |

---

## Detailed Usage

### Step 1: Load and Serialize Dataset

Converts a text dataset into a flat binary file where examples are separated by unique separator tokens. An accompanying `.size` file stores cumulative byte offsets.

```bash
# From HuggingFace Hub
python scripts/load_dataset.py --source huggingface \
    --name wikitext --subset wikitext-103-raw-v1 --split test \
    --save_dir data/

# From local text files
python scripts/load_dataset.py --source huggingface \
    --name text --data_dir /path/to/txt/files --split train \
    --save_dir data/

# With GPT-2 tokenization
python scripts/load_dataset.py --source huggingface \
    --name wikitext --subset wikitext-103-raw-v1 --split test \
    --save_dir data/ --tokenize --tokenizer gpt2
```

**Output:** `data/<name>.<split>` (binary) + `data/<name>.<split>.size` (offsets)

If you already have a serialized binary file from a prior deduplication run, skip this step.

### Step 2: Build Suffix Array

Constructs the suffix array index. This is the expensive one-time operation. For a dataset of size N, the suffix array requires `ceil(log2(N)/8) * N` bytes of disk space.

```bash
python scripts/build_suffix_array.py --data_path data/wikitext.test
```

For very large datasets (>10 GB), ensure the file descriptor limit is high enough:

```bash
ulimit -Sn 100000
python scripts/build_suffix_array.py --data_path data/wikitext.test
```

**Output:** `data/wikitext.test.table.bin`

If a suffix array already exists from a prior deduplication run, skip this step.

### Step 3: Query for Substring Occurrences

Count how many times a query string appears in the dataset:

```bash
# Direct string query
python scripts/query.py --data_path data/wikitext.test \
    --query "the meaning of life"

# Query from a file
python scripts/query.py --data_path data/wikitext.test \
    --query_file passage.txt

# Also print byte location of the first match
python scripts/query.py --data_path data/wikitext.test \
    --query "test" --print_location

# Use memory-mapped I/O for very large suffix arrays
python scripts/query.py --data_path data/wikitext.test \
    --query "test" --load_disk

# Tokenized query (dataset must have been tokenized in Step 1)
python scripts/query.py --data_path data/wikitext.test \
    --query "hello world" --tokenize --tokenizer gpt2
```

The suffix array only needs to be built once. You can run unlimited queries against it.

### Advanced Options

**Environment variables** for `run_pipeline.sh`:

| Variable | Description | Default |
|----------|-------------|---------|
| `DATASET_NAME` | Dataset name | `wikitext` |
| `DATASET_SUBSET` | Dataset subset | `wikitext-103-raw-v1` |
| `DATASET_SPLIT` | Dataset split | `test` |
| `SAVE_DIR` | Output directory | `data` |
| `QUERY` | Query string | `the` |
| `RUST_BINARY` | Path to Rust binary | `rust_cli/target/release/dedup_dataset` |

**Note on overlapping matches:** The count includes overlapping occurrences. For example, querying `"aa"` in the text `"aaaa"` returns 3, not 2. This differs from Python's `str.count()`.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Building the Rust CLI

```bash
cd rust_cli
cargo build --release
cargo test
```

---

## References

- [google-research/deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets) -- Original implementation
- [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) -- Research paper by Lee et al. (2021)
- [SA-IS Algorithm (Nong et al., 2009)](https://local.ugene.unipro.ru/tracker/secure/attachment/12144/Linear%20Suffix%20Array%20Construction%20by%20Almost%20Pure%20Induced-Sorting.pdf) -- Suffix array construction algorithm

---

## License

This project is based on code from [google-research/deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets), licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
