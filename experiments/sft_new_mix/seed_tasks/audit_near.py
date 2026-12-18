# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit near-duplicate merges in one store by printing sampled pairs that the rule would merge."""

import argparse
import difflib
import json

import numpy as np
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.sft_new_mix.seed_tasks import task_text
from experiments.sft_new_mix.seed_tasks.extract import read_columns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--store", required=True)
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    layout = json.loads(StoragePath(prefix_join(args.root, "layout.json")).read_text())
    chunks = [chunk for chunk in layout["chunks"] if chunk["store"] == args.store]
    tasks: list[str] = []
    full: list[np.ndarray] = []
    user: list[np.ndarray] = []
    for chunk in chunks:
        table = read_columns(
            prefix_join(prefix_join(args.root, "staging"), f"part-{chunk['index']:05d}.parquet"),
            ["task", "sig_full", "sig_user"],
        )
        tasks.extend(table["task"].to_pylist())
        full.extend(
            np.frombuffer(b"".join(table["sig_full"].to_pylist()), dtype=np.uint64).reshape(-1, task_text.HASHES)
        )
        user.extend(
            np.frombuffer(b"".join(table["sig_user"].to_pylist()), dtype=np.uint64).reshape(-1, task_text.HASHES)
        )
        if len(tasks) >= args.samples:
            break
    full_array = np.stack(full)
    user_array = np.stack(user)
    printed = 0
    for left in range(len(tasks)):
        matches = np.count_nonzero(full_array[left] == full_array, axis=1)
        user_matches = np.count_nonzero(user_array[left] == user_array, axis=1)
        candidates = np.flatnonzero(
            (matches >= task_text.NEAR_DUPLICATE_MATCHES) & (user_matches >= task_text.NEAR_DUPLICATE_MATCHES)
        )
        for right in candidates:
            if right <= left:
                continue
            print(f"=== pair {printed}: rows {left}/{right} shared={matches[right]}/32")
            first, second = tasks[left], tasks[right]
            print("chars", len(first), len(second))
            for line in list(difflib.unified_diff(first.splitlines(), second.splitlines(), lineterm="", n=1))[:20]:
                print(" ", line[:200])
            printed += 1
            break
        if printed >= args.pairs:
            break
    print("pairs printed", printed)


if __name__ == "__main__":
    main()
