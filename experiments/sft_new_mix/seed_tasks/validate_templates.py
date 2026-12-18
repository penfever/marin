# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate the chat-template layout of the 10/05 SFT stores.

Samples a few conversations per store, locates the first assistant turn, and reports the turn roles
that precede it and whether the expected markers are present. Prints one sample prefix per store
family so the extraction rules can be checked against real rows.
"""

import argparse
import re

from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.store.cache import CacheLedger
from levanter.store.tree_store import TreeStore
from rigging.filesystem.storage_path import prefix_join

from experiments.sft_new_mix.decontaminate_1005 import SPLIT, TOKEN_EXEMPLAR, read_stores

HEADER = re.compile(r"<\|start_header_id\|>(\w+)<\|end_header_id\|>")
OWNER = re.compile(
    r"<\|start_header_id\|>(\w+)<\|end_header_id\|>(.*?)(?=<\|start_header_id\||<\|eot_id\|>|<\|end_of_text\|>|$)", re.S
)
ROWS = 4


def sample(store_path: str, shard: str, start: int) -> list[str]:
    tree = TreeStore.open(TOKEN_EXEMPLAR, prefix_join(store_path, shard), mode="r")
    return [row["input_ids"] for row in tree.get_batch_sync(list(range(start, start + ROWS)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    _, stores = read_stores(args.manifest)
    tokenizer = load_tokenizer(stores[next(iter(stores))].tokenizer)
    bad: list[str] = []
    for name, store in sorted(stores.items()):
        split = prefix_join(store.cache_path, SPLIT)
        ledger = CacheLedger.load(split)
        shard = sorted(ledger.shard_rows)[0]
        rows = sample(split, shard, 0)
        roles_seen = []
        for tokens in rows:
            text = tokenizer.decode(tokens, skip_special_tokens=False)
            heads = HEADER.findall(text)
            roles_seen.append(heads)
        first = roles_seen[0]
        assistant = first.index("assistant") if "assistant" in first else -1
        prefix_roles = first[:assistant] if assistant > 0 else first
        print(
            f"{name} | rows={ledger.total_num_rows} | shards={len(ledger.shard_rows)} | roles={prefix_roles}", flush=True
        )
        if not all("assistant" in roles for roles in roles_seen):
            bad.append(name)
        if any(not roles for roles in roles_seen):
            bad.append(name)
        text = tokenizer.decode(rows[0], skip_special_tokens=False)
        print("  sample:", text[:400].replace("\n", "\\n"), flush=True)
        del text
    print("stores without an assistant turn in every sampled row or with no headers:", sorted(set(bad)))


if __name__ == "__main__":
    main()
