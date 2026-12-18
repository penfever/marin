# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Task rendering, normalization, and MinHash signatures for the 10/05 SFT-mix extraction.

A store row is one conversation rendered with Marin's chat template. The task is everything before the
first assistant turn: the system prompt, its tool definitions, and the user turns. Turn boundaries are
the template's ``<|start_header_id|>role<|end_header_id|>`` headers, so the task text is recoverable
from decoded tokens alone.

Two signatures feed deduplication. ``full`` covers every word of the task; ``user`` covers only the
user-turn words. A near-duplicate pair must clear the threshold on both, so tasks that share a long
system prompt but ask different questions stay distinct, and tasks that share a generic user turn but
carry different system instructions stay distinct too.
"""

import hashlib
import re

import numpy as np
import xxhash

ASSISTANT_MARKER = "<|start_header_id|>assistant<|end_header_id|>"
HEADER = re.compile(r"<\|start_header_id\|>([A-Za-z0-9_-]+)<\|end_header_id\|>")
SEGMENT = re.compile(
    r"<\|start_header_id\|>([A-Za-z0-9_-]+)<\|end_header_id\|>"
    r"(.*?)"
    r"(?=<\|start_header_id\||<\|eot_id\|>|<\|end_of_text\|>|\Z)",
    re.S,
)
WORD = re.compile(r"\w+")
SHINGLE = 13
HASHES = 64
"""MinHash hash count. 64 values resolve the 0.98 near-duplicate threshold to one or two values."""
NEAR_DUPLICATE_MATCHES = 63
"""Shared MinHash values (of 64) required on both signatures to call a pair near-duplicate (~0.98)."""
BANDS = 8
"""LSH bands, one MinHash value per band."""

_MULTIPLIERS = np.array(
    [int.from_bytes(hashlib.blake2b(bytes([k]), digest_size=8).digest(), "little") | 1 for k in range(SHINGLE)],
    dtype=np.uint64,
)
_PERMUTATIONS = np.array(
    [
        int.from_bytes(hashlib.blake2b(b"minhash" + bytes([k]), digest_size=8).digest(), "little") | 1
        for k in range(HASHES)
    ],
    dtype=np.uint64,
)


def assistant_token_offset(tokens: np.ndarray, marker_ids: list[int]) -> int | None:
    """Index of the first assistant-turn header in a token row, or ``None`` when the row has none."""
    first = np.flatnonzero(tokens == marker_ids[0])
    for start in first:
        if start + len(marker_ids) <= len(tokens) and np.array_equal(
            tokens[start : start + len(marker_ids)], np.asarray(marker_ids)
        ):
            return int(start)
    return None


def split_turns(text: str) -> list[tuple[str, str]]:
    """The (role, content) turns of a rendered chat string, in order."""
    return [(role, content) for role, content in SEGMENT.findall(text)]


def render_task(turns: list[tuple[str, str]]) -> str:
    """The task text: the system and user turn contents, in order, without template scaffolding."""
    return "\n\n".join(content.strip() for role, content in turns if role != "assistant" and content.strip())


def user_text(turns: list[tuple[str, str]]) -> str:
    """The task text restricted to user turns."""
    return "\n\n".join(content.strip() for role, content in turns if role == "user" and content.strip())


def words(text: str) -> list[str]:
    """Case-folded word tokens; Unicode-aware so non-English tasks keep their content."""
    return WORD.findall(text.casefold())


def word_ids(terms: list[str]) -> np.ndarray:
    """A deterministic 64-bit id per word, independent of the interpreter's hash seed."""
    return np.fromiter((xxhash.xxh64_intdigest(term) for term in terms), dtype=np.uint64, count=len(terms))


def content_hash(ids: np.ndarray) -> bytes:
    """A 16-byte hash of a word-id sequence; equal sequences hash equally across processes."""
    return hashlib.blake2b(ids.tobytes(), digest_size=16).digest()


def shingle_hashes(ids: np.ndarray) -> np.ndarray:
    """Polynomial hashes of every 13-word window; a shorter task is one window."""
    if len(ids) == 0:
        return np.zeros(0, dtype=np.uint64)
    if len(ids) < SHINGLE:
        return np.array(
            [int.from_bytes(hashlib.blake2b(ids.tobytes(), digest_size=8).digest(), "little")], dtype=np.uint64
        )
    windows = np.lib.stride_tricks.sliding_window_view(ids, SHINGLE)
    return (windows * _MULTIPLIERS).sum(axis=1, dtype=np.uint64)


def minhash(ids: np.ndarray) -> np.ndarray:
    """A 64-value MinHash of a word-id sequence; all-zero when the sequence is empty."""
    shingles = shingle_hashes(ids)
    if len(shingles) == 0:
        return np.zeros(HASHES, dtype=np.uint64)
    return (shingles[:, None] * _PERMUTATIONS[None, :]).min(axis=0)


def shared_hashes(left: np.ndarray, right: np.ndarray) -> int:
    """The count of equal MinHash values between two signatures."""
    return int(np.count_nonzero(left == right))
