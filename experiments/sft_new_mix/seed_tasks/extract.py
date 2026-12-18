# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extract the tasks of the 10/05 Snowball SFT mix into a private seed-task dataset.

Every store row is one rendered conversation. The task is the system prompt (with its tool
definitions) and user turns before the first assistant reply. The pipeline runs in four in-region
steps so the stores are read once and the text is staged before deduplication decides what survives:

1. ``layout`` records each store's shards, row counts, and the global row order.
2. ``stage`` decodes each conversation's prefix once and writes the rendered task with its
   normalized hashes and MinHash signatures.
3. ``plan`` deduplicates exactly and near-exactly, within and across stores, and writes the kept
   global row ids with per-store counts.
4. ``collect`` writes one parquet per store in the seed-task schema plus the stats that the README
   and manifest are built from.

``stage`` and ``collect`` run chunk-sized jobs through a process pool inside one Iris task; the
stores live in the same region as the job.
"""

import argparse
import gc
import json
import logging
import shutil
import tempfile
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.store.cache import CacheLedger
from levanter.store.tree_store import TreeStore
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.sft_new_mix.decontaminate_1005 import SPLIT, TOKEN_EXEMPLAR, read_stores
from experiments.sft_new_mix.seed_tasks import task_text
from experiments.sft_new_mix.seed_tasks.provenance import store_metas

logger = logging.getLogger(__name__)

CHUNK_ROWS = 20_000
TARGET_CHUNK_TOKENS = 50_000_000
READ_ROWS = 64
DEFAULT_WORKERS = 48
STAGE_ATTEMPTS = 3
COMPRESSION_LEVEL = 6

STAGING_SCHEMA = pa.schema(
    [
        ("global_id", pa.int64()),
        ("store", pa.string()),
        ("shard", pa.string()),
        ("row", pa.int64()),
        ("n_words", pa.int32()),
        ("n_user_words", pa.int32()),
        ("task_chars", pa.int32()),
        ("task_tokens", pa.int32()),
        ("full_hash", pa.binary(16)),
        ("sig_full", pa.binary(task_text.HASHES * 8)),
        ("sig_user", pa.binary(task_text.HASHES * 8)),
        ("task", pa.string()),
        ("skipped", pa.string()),
    ]
)

TASK_SCHEMA = pa.schema(
    [
        ("TASK", pa.string()),
        ("SOURCE", pa.string()),
        ("MODEL", pa.string()),
        ("HARNESS", pa.string()),
        ("RESPONSE", pa.string()),
        ("GRADER", pa.string()),
        ("LICENSE", pa.string()),
        ("TASK_ID", pa.string()),
        ("BACKEND", pa.string()),
        ("REVISION", pa.string()),
        ("ENV_SPEC", pa.string()),
    ]
)

GRADER = "none"
SAMPLE_CHARS = 1_200
SAMPLES_PER_STORE = 2

_TOKENIZER = None
_MARKER_IDS: list[int] = []


def _worker_init(tokenizer_path: str) -> None:
    global _TOKENIZER, _MARKER_IDS
    _TOKENIZER = load_tokenizer(tokenizer_path)
    _MARKER_IDS = _TOKENIZER.encode(task_text.ASSISTANT_MARKER, add_special_tokens=False)


@dataclass(frozen=True)
class Chunk:
    index: int
    store: str
    shard: str
    cache_path: str
    row_start: int
    rows: int
    offset: int


def write_parquet(table: pa.Table, destination: str) -> None:
    """Write a table through a local file so S3 sees one streaming upload."""
    with tempfile.TemporaryDirectory(prefix="seed_tasks_") as directory:
        local = Path(directory) / "part.parquet"
        pq.write_table(table, local, compression="zstd", compression_level=COMPRESSION_LEVEL)
        with local.open("rb") as source, StoragePath(destination).open("wb") as target:
            shutil.copyfileobj(source, target, length=1 << 24)


def read_columns(path: str, columns: list[str]) -> pa.Table:
    with StoragePath(path).open("rb") as stream:
        return pq.read_table(stream, columns=columns)


def build_layout(manifest: str) -> dict:
    """Every store's shards, row counts, and the global row order split into chunks."""
    raw, stores = read_stores(manifest)
    layout = {
        "manifest": manifest,
        "meta": {k: v for k, v in raw.items() if k != "stores"},
        "stores": {},
        "chunks": [],
    }
    offset = 0
    for name in sorted(stores):
        store = stores[name]
        ledger = CacheLedger.load(prefix_join(store.cache_path, SPLIT))
        shards = sorted(ledger.shard_rows)
        layout["stores"][name] = {
            "cache_path": store.cache_path,
            "tokenizer": store.tokenizer,
            "shards": shards,
            "rows": {shard: ledger.shard_rows[shard] for shard in shards},
            "total_rows": ledger.total_num_rows,
            "tokens": ledger.field_counts.get("input_ids", 0),
        }
        for shard in shards:
            rows_in_shard = ledger.shard_rows[shard]
            tokens_in_shard = ledger.field_counts_by_shard.get(shard, {}).get("input_ids", 0)
            per_row = tokens_in_shard / rows_in_shard if rows_in_shard else 0
            chunk_rows = min(CHUNK_ROWS, max(500, int(TARGET_CHUNK_TOKENS / per_row))) if per_row else CHUNK_ROWS
            start = 0
            while start < ledger.shard_rows[shard]:
                rows = min(chunk_rows, ledger.shard_rows[shard] - start)
                layout["chunks"].append(
                    {
                        "index": len(layout["chunks"]),
                        "store": name,
                        "shard": shard,
                        "cache_path": store.cache_path,
                        "row_start": start,
                        "rows": rows,
                        "offset": offset,
                    }
                )
                offset += rows
                start += rows
    layout["total_rows"] = offset
    return layout


def _stage_rows(chunk: Chunk) -> list[dict]:
    store = TreeStore.open(TOKEN_EXEMPLAR, prefix_join(prefix_join(chunk.cache_path, SPLIT), chunk.shard), mode="r")
    rows: list[dict] = []
    for start in range(chunk.row_start, chunk.row_start + chunk.rows, READ_ROWS):
        indices = list(range(start, min(start + READ_ROWS, chunk.row_start + chunk.rows)))
        batch = store.get_batch_sync(indices)
        for row_index, row in zip(indices, batch, strict=True):
            record = _stage_row(np.asarray(row["input_ids"]))
            record.update(store=chunk.store, shard=chunk.shard, row=row_index)
            rows.append(record)
    return rows


def _stage_row(tokens: np.ndarray) -> dict:
    assert _TOKENIZER is not None
    record = {
        "n_words": 0,
        "n_user_words": 0,
        "task_chars": 0,
        "task_tokens": 0,
        "full_hash": b"\x00" * 16,
        "sig_full": b"\x00" * (task_text.HASHES * 8),
        "sig_user": b"\x00" * (task_text.HASHES * 8),
        "task": "",
        "skipped": "",
    }
    offset = task_text.assistant_token_offset(tokens, _MARKER_IDS)
    if offset is None:
        record["skipped"] = "no_assistant_turn"
        return record
    if offset == 0:
        record["skipped"] = "assistant_first"
        return record
    text = _TOKENIZER.decode(tokens[:offset], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    turns = task_text.split_turns(text)
    task = task_text.render_task(turns).strip()
    if not task:
        record["skipped"] = "empty_task"
        return record
    full_words = task_text.words(task)
    if not full_words:
        record["skipped"] = "no_word_tokens"
        return record
    user_words = task_text.words(task_text.user_text(turns))
    record.update(
        n_words=len(full_words),
        n_user_words=len(user_words),
        task_chars=len(task),
        task_tokens=offset,
        full_hash=task_text.content_hash(task_text.word_ids(full_words)),
        sig_full=task_text.minhash(task_text.word_ids(full_words)).tobytes(),
        sig_user=task_text.minhash(task_text.word_ids(user_words)).tobytes(),
        task=task,
    )
    return record


def stage_chunk(chunk: Chunk, staging: str) -> str:
    """Stage one chunk, retrying transient errors and releasing the worker's memory afterwards."""
    destination = prefix_join(staging, f"part-{chunk.index:05d}.parquet")
    marker = prefix_join(staging, f"part-{chunk.index:05d}.done")
    last: Exception | None = None
    try:
        for attempt in range(STAGE_ATTEMPTS):
            try:
                rows = _stage_rows(chunk)
                for position, row in enumerate(rows):
                    row["global_id"] = chunk.offset + position
                write_parquet(pa.Table.from_pylist(rows, schema=STAGING_SCHEMA), destination)
                StoragePath(marker).write_text("")
                return destination
            except Exception as error:
                last = error
                logger.warning("stage %s attempt %d failed: %s", destination, attempt, error)
                logger.warning(traceback.format_exc())
                time.sleep(5 * (attempt + 1))
    finally:
        # PyArrow's pool and the interpreter heap otherwise grow with every chunk in a long-lived worker.
        pa.default_memory_pool().release_unused()
        gc.collect()
    raise RuntimeError(f"staging {destination} failed") from last


def run_stage(layout: dict, staging: str, workers: int) -> dict:
    tokenizer = next(iter(layout["stores"].values()))["tokenizer"]
    chunks = [Chunk(**chunk) for chunk in layout["chunks"]]
    pending = [
        chunk for chunk in chunks if not StoragePath(prefix_join(staging, f"part-{chunk.index:05d}.done")).exists()
    ]
    logger.info("staging %d of %d chunks with %d workers", len(pending), len(chunks), workers)
    failures = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(tokenizer,)) as pool:
        futures = {pool.submit(stage_chunk, chunk, staging): chunk for chunk in pending}
        for done, future in enumerate(as_completed(futures), start=1):
            chunk = futures[future]
            try:
                future.result()
            except Exception as error:
                logger.error("chunk %s/%s row %d failed: %s", chunk.store, chunk.shard, chunk.row_start, error)
                failures.append(chunk.index)
            if done % 50 == 0:
                logger.info("staged %d/%d chunks", done, len(pending))
    if failures:
        raise RuntimeError(f"{len(failures)} chunks failed, first index {failures[0]}")
    return {"staged": len(pending)}


def _leader(global_ids: np.ndarray, members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The first global id of every equal-hash run, and each row's run representative."""
    keys_view = members.view("V16").reshape(-1)
    order = np.argsort(keys_view, kind="stable")
    sorted_ids = global_ids[order]
    keys = keys_view[order]
    boundaries = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
    group = np.repeat(np.arange(len(boundaries)), np.diff(np.concatenate((boundaries, [len(keys)]))))
    representatives = np.empty(len(global_ids), dtype=np.int64)
    representatives[order] = sorted_ids[boundaries][group]
    return sorted_ids[boundaries], representatives


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, node: int) -> int:
        parent = self.parent
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1


def near_dedup(global_ids: np.ndarray, sig_full: np.ndarray, sig_user: np.ndarray) -> np.ndarray:
    """Cluster near-duplicates; return each row's cluster representative global id."""
    count = len(global_ids)
    union = UnionFind(count)
    needed = task_text.NEAR_DUPLICATE_MATCHES
    for band in range(task_text.BANDS):
        keys = sig_full[:, band]
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.flatnonzero(np.concatenate(([True], sorted_keys[1:] != sorted_keys[:-1])))
        ends = np.concatenate((starts[1:], [count]))
        for start, end in zip(starts, ends, strict=True):
            if end - start < 2:
                continue
            members = order[start + 1 : end]
            base = int(order[start])
            shared_full = np.count_nonzero(sig_full[members] == sig_full[base], axis=1)
            shared_user = np.count_nonzero(sig_user[members] == sig_user[base], axis=1)
            for member in members[(shared_full >= needed) & (shared_user >= needed)]:
                union.union(base, int(member))
    roots = np.array([union.find(index) for index in range(count)], dtype=np.int64)
    representatives = np.full(count, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(representatives, roots, global_ids)
    return representatives[roots]


def store_of(global_id: int, chunks: list[dict]) -> str:
    left, right = 0, len(chunks) - 1
    while left < right:
        middle = (left + right + 1) // 2
        if chunks[middle]["offset"] <= global_id:
            left = middle
        else:
            right = middle - 1
    return chunks[left]["store"]


def run_plan(layout: dict, staging: str, plan: str) -> dict:
    files = [prefix_join(staging, f"part-{chunk['index']:05d}.parquet") for chunk in layout["chunks"]]
    ids_parts, hash_parts, skipped_parts = [], [], []
    skipped_reasons: dict[str, dict[str, int]] = {name: {} for name in layout["stores"]}
    for chunk, path in zip(layout["chunks"], files, strict=True):
        table = read_columns(path, ["global_id", "full_hash", "skipped"])
        ids_parts.append(table["global_id"].to_numpy())
        hash_parts.append(np.frombuffer(b"".join(table["full_hash"].to_pylist()), dtype=np.uint8).reshape(-1, 16))
        skipped_parts.append(np.array([len(value) > 0 for value in table["skipped"].to_pylist()]))
        counted = pc.value_counts(table["skipped"])
        for value, count in zip(counted.field("values").to_pylist(), counted.field("counts").to_pylist(), strict=True):
            if value:
                bucket = skipped_reasons[chunk["store"]]
                bucket[value] = bucket.get(value, 0) + int(count)
    global_ids = np.concatenate(ids_parts)
    hashes = np.concatenate(hash_parts)
    skipped = np.concatenate(skipped_parts)
    logger.info("read %d rows, %d skipped", len(global_ids), int(skipped.sum()))

    task_ids = global_ids[~skipped]
    kept_exact, _ = _leader(task_ids, hashes[~skipped])
    exact_dropped = np.setdiff1d(task_ids, kept_exact, assume_unique=True)
    logger.info("exact dedup: %d unique, %d duplicates", len(kept_exact), len(exact_dropped))

    position = {int(global_id): index for index, global_id in enumerate(kept_exact)}
    sig_full = np.zeros((len(kept_exact), task_text.HASHES), dtype=np.uint64)
    sig_user = np.zeros((len(kept_exact), task_text.HASHES), dtype=np.uint64)
    for path in files:
        table = read_columns(path, ["global_id", "sig_full", "sig_user"])
        ids = table["global_id"].to_numpy()
        mask = np.array([int(global_id) in position for global_id in ids])
        if not mask.any():
            continue
        rows = [position[int(global_id)] for global_id in ids[mask]]
        full = np.frombuffer(b"".join(table["sig_full"].to_pylist()), dtype=np.uint64).reshape(-1, task_text.HASHES)
        user = np.frombuffer(b"".join(table["sig_user"].to_pylist()), dtype=np.uint64).reshape(-1, task_text.HASHES)
        sig_full[rows] = full[mask]
        sig_user[rows] = user[mask]
    logger.info("loaded %d signatures", len(kept_exact))

    representatives = near_dedup(kept_exact, sig_full, sig_user)
    keep = np.unique(representatives)
    near_dropped = np.setdiff1d(kept_exact, keep, assume_unique=True)
    logger.info("near dedup: %d tasks kept, %d near duplicates", len(keep), len(near_dropped))

    counts = {
        name: {"conversations": 0, "skipped": 0, "exact_duplicates": 0, "near_duplicates": 0, "tasks_kept": 0}
        for name in layout["stores"]
    }
    for chunk in layout["chunks"]:
        counts[chunk["store"]]["conversations"] += chunk["rows"]
    for global_id in global_ids[skipped]:
        counts[store_of(int(global_id), layout["chunks"])]["skipped"] += 1
    for global_id in exact_dropped:
        counts[store_of(int(global_id), layout["chunks"])]["exact_duplicates"] += 1
    for global_id in near_dropped:
        counts[store_of(int(global_id), layout["chunks"])]["near_duplicates"] += 1
    for global_id in keep:
        counts[store_of(int(global_id), layout["chunks"])]["tasks_kept"] += 1

    stats = {
        "total_rows": len(global_ids),
        "skipped": int(skipped.sum()),
        "unique_exact": len(kept_exact),
        "exact_duplicates": len(exact_dropped),
        "total_tasks": len(keep),
        "near_duplicates": len(near_dropped),
        "stores": counts,
    }
    StoragePath(prefix_join(plan, "keep.npy")).write_bytes(keep.tobytes())
    StoragePath(prefix_join(plan, "stats.json")).write_text(json.dumps(stats, indent=1) + "\n")
    return stats


def slug(store: str) -> str:
    return store.replace("/", "__")


def run_collect(layout: dict, staging: str, plan: str, destination: str) -> dict:
    keep = np.frombuffer(StoragePath(prefix_join(plan, "keep.npy")).read_bytes(), dtype=np.int64)
    stats = json.loads(StoragePath(prefix_join(plan, "stats.json")).read_text())
    metas = store_metas(list(layout["stores"]))
    samples: dict[str, list[str]] = defaultdict(list)
    written: dict[str, str] = {}
    tasks_root = prefix_join(destination, "tasks")
    kept_total = 0
    current = None
    batches: list[pa.Table] = []
    target = ""

    def flush() -> None:
        nonlocal kept_total, batches
        if batches:
            write_parquet(pa.concat_tables(batches), target)
            written[current] = target
            kept_total += sum(len(batch) for batch in batches)
            batches = []

    for chunk in layout["chunks"]:
        path = prefix_join(staging, f"part-{chunk['index']:05d}.parquet")
        if chunk["store"] != current:
            flush()
            current = chunk["store"]
            target = prefix_join(tasks_root, slug(current) + ".parquet")
        table = read_columns(path, ["global_id", "task", "full_hash", "n_words"])
        ids = table["global_id"].to_numpy()
        left = np.searchsorted(keep, ids)
        left[left == len(keep)] = len(keep) - 1
        mask = keep[left] == ids
        if not mask.any():
            continue
        selected = table.filter(pa.array(mask))
        meta = metas[current]
        words = selected["n_words"].to_numpy()
        accumulated = stats["stores"][current]
        accumulated["words_total"] = accumulated.get("words_total", 0) + int(words.sum())
        accumulated["under_50_words"] = accumulated.get("under_50_words", 0) + int((words < 50).sum())
        rows = []
        for task, full_hash in zip(selected["task"].to_pylist(), selected["full_hash"].to_pylist(), strict=True):
            rows.append(
                {
                    "TASK": task,
                    "SOURCE": current,
                    "MODEL": meta.model,
                    "HARNESS": meta.harness,
                    "RESPONSE": "",
                    "GRADER": GRADER,
                    "LICENSE": meta.license,
                    "TASK_ID": full_hash.hex()[:16],
                    "BACKEND": "",
                    "REVISION": meta.revision,
                    "ENV_SPEC": "",
                }
            )
            if len(samples[current]) < SAMPLES_PER_STORE:
                samples[current].append(task[:SAMPLE_CHARS])
        batches.append(pa.Table.from_pylist(rows, schema=TASK_SCHEMA))
    flush()
    logger.info("collected %d tasks", kept_total)

    for name, counts in stats["stores"].items():
        counts["file"] = written.get(name, "")
        counts["samples"] = samples.get(name, [])
        kept = counts["tasks_kept"] or 1
        counts["mean_words"] = round(counts.get("words_total", 0) / kept, 1)
        counts["thin_share"] = round(counts.get("under_50_words", 0) / kept, 3)
    stats["collected"] = kept_total
    stats["stores_meta"] = {name: vars(metas[name]) for name in layout["stores"]}
    StoragePath(prefix_join(destination, "stats.json")).write_text(json.dumps(stats, indent=1) + "\n")
    return stats


def show_stats(root: str) -> None:
    """Print the plan's per-store counts; the largest stores and the lowest keep ratios first."""
    stats = json.loads(StoragePath(prefix_join(prefix_join(root, "plan"), "stats.json")).read_text())
    logger.info(
        "rows=%d tasks=%d exact=%d near=%d skipped=%d",
        stats["total_rows"],
        stats["total_tasks"],
        stats["exact_duplicates"],
        stats["near_duplicates"],
        stats["skipped"],
    )
    ranked = sorted(stats["stores"].items(), key=lambda item: -item[1]["tasks_kept"])
    for name, counts in ranked[:25]:
        logger.info("TOP %s %s", name, counts)
    logger.info("lowest keep ratios (stores seeded with more than 1000 conversations):")
    ratios = sorted(
        (
            (counts["tasks_kept"] / (counts["conversations"] - counts["skipped"]), name, counts)
            for name, counts in stats["stores"].items()
            if counts["conversations"] - counts["skipped"] > 1000
        ),
        key=lambda item: item[0],
    )
    for ratio, name, counts in ratios[:15]:
        logger.info("LOW %.3f %s %s", ratio, name, counts)
    logger.info("skipped reasons: %s", stats.get("skipped_reasons"))


def write_readme(root: str) -> None:
    stats = json.loads(StoragePath(prefix_join(root, "stats.json")).read_text())
    readme = render_readme(stats)
    StoragePath(prefix_join(root, "README.md")).write_text(readme)
    logger.info("README preview:\n%s", readme[:6000])


STORE_DESCRIPTIONS: dict[str, str] = {
    "agenttrove": "Terminal agent rollouts over coding and CLI tasks, distilled from open-weight teachers.",
    "agenttrove-glm53-compactions": "GLM-5.3 compaction summaries paired with their AgentTrove histories.",
    "glm-5.2-kernelgym-rollouts": "GLM-5.2 kernel-optimization repair loops on KernelGym tasks.",
    "identity-data": "Marin identity conversations that state the model's name, owner, and lineage.",
    "openthoughts4-code-glm-5.2-n4": "GLM-5.2 code reasoning responses on the OpenThoughts4 prompt set.",
    "science-tool-use-conversations": "GLM-5.3 science self-play with shellsim tool calls.",
    "synthetic-misconceptions-conversations": "GLM-5.3 conversations that correct common misconceptions.",
    "ultrachat-persona-conversations": "GLM-5.3 persona-driven chat seeded from UltraChat openers.",
    "wildchat-glm53-format-completions": "GLM-5.3 answers to WildChat prompts in a fixed output format.",
}


def describe_store(name: str, info: dict) -> str:
    """One line describing what a store's conversations are."""
    if name in STORE_DESCRIPTIONS:
        return STORE_DESCRIPTIONS[name]
    if name.startswith("penfever-traces/"):
        _, cohort, task = name.split("/")
        return (
            f"`{task}` tasks answered by {info['model']} in the {info['harness']} harness "
            f"(OT-Agent cohort `{cohort}`)."
        )
    if name.startswith("open_swe_traces/"):
        _, version, harness, _, task = name.split("/")
        return (
            f"`{task.replace('_', '-')}` tasks solved by {info['model']} in the {harness} harness "
            f"(NVIDIA Open-SWE-Traces `{version}`)."
        )
    if name.startswith("nemotron_sft_v3/"):
        subset = name.split("/", 1)[1].replace("/", " ")
        return f"NVIDIA Nemotron SFT v3 conversations for the `{subset}` subset."
    return "Conversations from the 10/05 SFT mix."


def render_readme(stats: dict) -> str:
    stores = stats["stores"]
    meta = stats["stores_meta"]
    features = "\n".join(f"  - name: {name}\n    dtype: string" for name in [field.name for field in TASK_SCHEMA])
    lines = [
        "---",
        "dataset_info:",
        "  features:",
        features,
        "  splits:",
        "  - name: train",
        f"    num_examples: {stats['total_tasks']}",
        "configs:",
        "- config_name: default",
        "  data_files:",
        "  - split: train",
        "    path: data/*.parquet",
        "---",
        "",
        "# 10/05 SFT-mix seed tasks",
        "",
        "Tasks extracted from the 216 decontaminated stores of the 10/05 Snowball SFT mix. Every row is",
        "the system prompt (with its tool definitions) and user turns of one conversation, cut before the",
        "first assistant reply. Responses are intentionally empty.",
        "",
        f"- Conversations read: {stats['total_rows']:,}",
        f"- Tasks kept: {stats['total_tasks']:,}",
        f"- Exact duplicates removed: {stats['exact_duplicates']:,}",
        f"- Near-exact duplicates removed: {stats['near_duplicates']:,}",
        f"- Rows skipped: {stats['skipped']:,} (no assistant turn, empty task, or no word tokens)",
        "",
        "## How tasks were built",
        "",
        "TASK joins the system-prompt and user-turn contents before the first assistant turn; the template",
        "headers are removed and the turn text is kept verbatim, so tool definitions stay in place.",
        "SOURCE is the store name. MODEL and HARNESS name the teacher and agent harness recorded in the",
        "store name, when the name records them. RESPONSE is empty. GRADER is `none`: these stores keep",
        "no verifier. ENVIRONMENT/ENV_SPEC is empty because the tokenized stores carry no environment",
        "spec. LICENSE is the upstream dataset card's declared license at the pinned revision.",
        "",
        "Duplicates are removed across the whole mix: rows with the same case-folded word sequence, then",
        "near-duplicates whose MinHash signatures (13-word shingles, 64 hashes) share at least 63 values",
        "on both the full task and the user-turn text. Boilerplate system prompts alone do not merge tasks,",
        "and neither do tasks that share a header but ask different questions.",
        "Where several stores hold the same task, the earliest store in name order is kept.",
        "",
        "The thin share is the share of a store's kept tasks under 50 words. A high share marks",
        "conversations whose",
        "instruction is generic because the files or repository state lived in the run environment, not",
        "in the conversation text; such TASK values carry the instruction but not the missing context.",
        "",
        "## Per-store counts",
        "",
        "| store | conversations | tasks kept | exact dups | near dups | mean words | thin share "
        "| model | harness | license |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for name in sorted(stores):
        counts = stores[name]
        info = meta[name]
        lines.append(
            f"| `{name}` | {counts['conversations']:,} | {counts['tasks_kept']:,} | "
            f"{counts['exact_duplicates']:,} | {counts['near_duplicates']:,} | {counts['mean_words']} | "
            f"{counts['thin_share']:.0%} | {info['model'] or '—'} | {info['harness'] or '—'} | {info['license']} |"
        )
    collapsed = [
        name
        for name, counts in sorted(stores.items())
        if counts["conversations"] > 1000 and counts["tasks_kept"] < 0.05 * counts["conversations"]
    ]
    if collapsed:
        lines.append("")
        lines.append(
            "Stores whose conversations collapse to few distinct tasks, because their prompts repeat or the "
            "distinguishing state lived in the run environment rather than the conversation text: "
            + ", ".join(f"`{name}`" for name in collapsed)
            + "."
        )
    lines.extend(["", "## Samples", ""])
    for name in sorted(stores):
        lines.append(f"### `{name}`")
        lines.append("")
        lines.append(describe_store(name, meta[name]))
        lines.append("")
        lines.append(
            f"Upstream `{meta[name]['dataset']}@{meta[name]['revision']}`, license: {meta[name]['license']}."
            + (f" {meta[name]['notes']}." if meta[name]["notes"] else "")
        )
        lines.append("")
        for sample in stores[name]["samples"]:
            lines.append("~~~~")
            lines.append(sample)
            lines.append("~~~~")
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--step", required=True, choices=["layout", "stage", "plan", "collect", "stats", "readme"])
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    configure_logging(logging.INFO)
    layout_path = prefix_join(args.root, "layout.json")
    staging = prefix_join(args.root, "staging")
    plan = prefix_join(args.root, "plan")

    if args.step == "layout":
        layout = build_layout(args.manifest)
        StoragePath(layout_path).write_text(json.dumps(layout, indent=1) + "\n")
        logger.info(
            "layout: %d stores, %d chunks, %d rows",
            len(layout["stores"]),
            len(layout["chunks"]),
            layout["total_rows"],
        )
        return
    layout = json.loads(StoragePath(layout_path).read_text())
    if args.step == "stage":
        run_stage(layout, staging, args.workers)
    elif args.step == "plan":
        run_plan(layout, staging, plan)
    elif args.step == "collect":
        run_collect(layout, staging, plan, args.root)
    elif args.step == "stats":
        show_stats(args.root)
    elif args.step == "readme":
        write_readme(args.root)


if __name__ == "__main__":
    main()
