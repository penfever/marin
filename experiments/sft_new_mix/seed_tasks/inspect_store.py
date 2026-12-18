# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print staged task samples for one store, for checking extraction and deduplication by hand."""

import argparse
import json

import numpy as np
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.sft_new_mix.seed_tasks.extract import read_columns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--store", required=True)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    layout = json.loads(StoragePath(prefix_join(args.root, "layout.json")).read_text())
    chunks = [chunk for chunk in layout["chunks"] if chunk["store"] == args.store]
    words, chars = [], []
    printed = 0
    for chunk in chunks:
        table = read_columns(
            prefix_join(prefix_join(args.root, "staging"), f"part-{chunk['index']:05d}.parquet"),
            ["n_words", "task_chars", "task", "global_id"],
        )
        words.append(table["n_words"].to_numpy())
        chars.append(table["task_chars"].to_numpy())
        if printed < args.samples:
            for task in table["task"].slice(0, args.samples - printed).to_pylist():
                print(f"--- sample {printed} ---\n{task[:1500]}\n", flush=True)
                printed += 1
    words = np.concatenate(words)
    chars = np.concatenate(chars)
    print(
        f"{args.store}: rows={len(words)} words min/median/max={words.min()}/{int(np.median(words))}/{words.max()} "
        f"chars median={int(np.median(chars))} distinct word counts={len(np.unique(words))}"
    )
    print("word-count quantiles", np.percentile(words, [1, 5, 25, 50, 75, 95, 99]).astype(int).tolist())


if __name__ == "__main__":
    main()
