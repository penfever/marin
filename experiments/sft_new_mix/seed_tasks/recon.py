# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconnaissance for the 10/05 SFT-mix task extraction.

Reads the decontaminated 10/05 store manifest, records each store's ledger totals, and decodes the
first conversation of every store to confirm the chat-template turn markers and the position of the
first assistant reply. Writes one JSON report to the output path.
"""

import argparse
import json

from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.store.cache import CacheLedger
from levanter.store.tree_store import TreeStore
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.sft_new_mix.decontaminate_1005 import SPLIT, TOKEN_EXEMPLAR, read_stores

ASSISTANT = "<|start_header_id|>assistant<|end_header_id|>"
USER = "<|start_header_id|>user<|end_header_id|>"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    raw, stores = read_stores(args.manifest)
    tokenizer = load_tokenizer(stores[next(iter(stores))].tokenizer)
    report = {"manifest": args.manifest, "meta": {k: v for k, v in raw.items() if k != "stores"}, "stores": {}}
    for name, store in sorted(stores.items()):
        split = prefix_join(store.cache_path, SPLIT)
        ledger = CacheLedger.load(split)
        shard = sorted(ledger.shard_rows)[0]
        tree = TreeStore.open(TOKEN_EXEMPLAR, prefix_join(split, shard), mode="r")
        fields = list(tree.tree)
        row = tree.get_batch_sync([0])[0]["input_ids"]
        text = tokenizer.decode(row, skip_special_tokens=False)
        first_assistant = text.find(ASSISTANT)
        record = {
            "rows": ledger.total_num_rows,
            "shards": len(ledger.shard_rows),
            "tokens": ledger.field_counts.get("input_ids"),
            "fields": fields,
            "first_row_tokens": len(row),
            "first_row_head": text[:600],
            "first_row_assistant_pos": first_assistant,
            "first_row_user_count": text.count(USER),
            "first_row_assistant_count": text.count(ASSISTANT),
        }
        report["stores"][name] = record
        print(name, record["rows"], record["tokens"], fields, first_assistant, flush=True)

    StoragePath(args.output).write_text(json.dumps(report, indent=1))
    print("total rows", sum(r["rows"] for r in report["stores"].values()))
    print("total tokens", sum(r["tokens"] or 0 for r in report["stores"].values()))


if __name__ == "__main__":
    main()
