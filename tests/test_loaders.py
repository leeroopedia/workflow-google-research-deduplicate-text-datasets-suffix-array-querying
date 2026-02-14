"""Tests for dataset loader utilities."""

import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest


class TestUIDCounter:
    """Test the UID separator generation."""

    def test_separator_uniqueness(self):
        from src.loaders.huggingface_loader import _UIDCounter

        counter = _UIDCounter()
        seps = [counter.next_separator() for _ in range(100)]
        assert len(set(seps)) == 100, "All separators should be unique"

    def test_separator_format(self):
        from src.loaders.huggingface_loader import _UIDCounter

        counter = _UIDCounter()
        sep = counter.next_separator(pre_sep=b"\xff\xff", post_sep=b"")
        assert sep[:2] == b"\xff\xff"
        uid = struct.unpack("<I", sep[2:])[0]
        assert uid == 1

    def test_custom_separators(self):
        from src.loaders.huggingface_loader import _UIDCounter

        counter = _UIDCounter()
        sep = counter.next_separator(pre_sep=b"\xaa", post_sep=b"\xbb")
        assert sep[0:1] == b"\xaa"
        assert sep[-1:] == b"\xbb"


class TestQueryEncoding:
    """Test query encoding for the count_occurrences module."""

    def test_raw_encoding(self):
        from src.querying.count_occurrences import _encode_query

        result = _encode_query("hello", tokenize=False, tokenizer_name="gpt2")
        assert result == b"hello"

    def test_utf8_encoding(self):
        from src.querying.count_occurrences import _encode_query

        result = _encode_query("cafe\u0301", tokenize=False, tokenizer_name="gpt2")
        assert result == "cafe\u0301".encode("utf-8")
