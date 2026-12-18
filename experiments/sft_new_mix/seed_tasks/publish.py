# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the extracted 10/05 SFT-mix tasks to regional S3 and a private Hugging Face dataset.

Reads the work root's ``stats.json`` and task parquets, writes ``README.md``, ``manifest.json``, and
``manifest.csv`` beside them in the publish root, and uploads the same files to the private dataset.
The task parquets are copied across regions once; the job runs where the Hugging Face token lives.
"""

import argparse
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.sft_new_mix.seed_tasks.extract import TASK_SCHEMA, render_readme

MANIFEST_FIELDS = [
    "source",
    "repo",
    "revision",
    "license",
    "agentic",
    "sft_tasks_only",
    "model",
    "harness",
    "grader",
    "total_rows",
    "kept_rows",
    "exact_duplicates",
    "near_duplicates",
    "skipped",
    "file",
    "notes",
]


def get_token() -> str:
    for path in (os.environ.get("HF_TOKEN_PATH", ""), "/run/rigging/secrets/HF_TOKEN"):
        if path and Path(path).is_file():
            token = Path(path).read_text(encoding="utf-8").strip()
            if token:
                return token
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN not found")
    return token


def copy_file(source: str, destination: str) -> None:
    with StoragePath(source).open("rb") as reader, StoragePath(destination).open("wb") as writer:
        shutil.copyfileobj(reader, writer, length=1 << 24)


def write_manifest(stats: dict, dataset: str, publish_root: str) -> dict:
    meta = stats["stores_meta"]
    rows = []
    for name in sorted(stats["stores"]):
        counts = stats["stores"][name]
        info = meta[name]
        rows.append(
            {
                "source": name,
                "repo": info["dataset"],
                "revision": info["revision"],
                "license": info["license"],
                "agentic": bool(info["harness"]),
                "sft_tasks_only": True,
                "model": info["model"],
                "harness": info["harness"],
                "grader": "none",
                "total_rows": counts["conversations"],
                "kept_rows": counts["tasks_kept"],
                "exact_duplicates": counts["exact_duplicates"],
                "near_duplicates": counts["near_duplicates"],
                "skipped": counts["skipped"],
                "file": counts["file"],
                "notes": info["notes"],
            }
        )
    manifest = {
        "dataset": dataset,
        "schema": [field.name for field in TASK_SCHEMA],
        "task_rule": "system prompt and user turns before the first assistant header, template headers removed",
        "dedup": {
            "exact": "case-folded word sequence",
            "near": "13-word shingles, 64 MinHash values, at least 63 shared on both the full task and the user text",
            "representative": "earliest store in name order, then shard and row",
        },
        "total_conversations": stats["total_rows"],
        "total_tasks": stats["total_tasks"],
        "exact_duplicates": stats["exact_duplicates"],
        "near_duplicates": stats["near_duplicates"],
        "skipped": stats["skipped"],
        "stores": rows,
    }
    StoragePath(prefix_join(publish_root, "manifest.json")).write_text(json.dumps(manifest, indent=1) + "\n")
    with tempfile.TemporaryDirectory(prefix="manifest_") as directory:
        local = Path(directory) / "manifest.csv"
        with local.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        with local.open("rb") as reader, StoragePath(prefix_join(publish_root, "manifest.csv")).open("wb") as target:
            shutil.copyfileobj(reader, target)
    return manifest


def upload_metadata(api: HfApi, args, readme: str) -> None:
    """Upload only README and manifest files, leaving the task parquets in place."""
    with tempfile.TemporaryDirectory(prefix="hf_meta_") as directory:
        staging = Path(directory)
        (staging / "README.md").write_text(readme)
        for name in ("manifest.json", "manifest.csv"):
            with (
                StoragePath(prefix_join(args.publish_root, name)).open("rb") as reader,
                (staging / name).open("wb") as writer,
            ):
                shutil.copyfileobj(reader, writer)
        api.upload_folder(
            folder_path=str(staging),
            repo_id=args.dataset,
            repo_type="dataset",
            commit_message="Refresh the dataset card and manifest",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--publish-root", required=True)
    parser.add_argument("--dataset", default="open-athena/sft-1005-seed-tasks")
    parser.add_argument("--commit", required=True)
    parser.add_argument(
        "--metadata-only", action="store_true", help="Refresh README and manifests without copying tasks."
    )
    args = parser.parse_args()

    stats = json.loads(StoragePath(prefix_join(args.work_root, "stats.json")).read_text())
    readme = render_readme(stats)
    StoragePath(prefix_join(args.publish_root, "README.md")).write_text(readme)
    write_manifest(stats, args.dataset, args.publish_root)

    api = HfApi(token=get_token())
    api.create_repo(repo_id=args.dataset, repo_type="dataset", private=True, exist_ok=True)
    info = api.dataset_info(args.dataset)
    assert info.private is True, f"refusing to publish: {args.dataset} is not private"

    if args.metadata_only:
        upload_metadata(api, args, readme)
        print(f"METADATA_OK dataset={args.dataset} private={api.dataset_info(args.dataset).private}")
        return

    files = sorted(stats["stores"][name]["file"] for name in stats["stores"] if stats["stores"][name]["file"])
    with tempfile.TemporaryDirectory(prefix="hf_stage_") as directory:
        staging = Path(directory)
        for index, source in enumerate(files):
            if not StoragePath(source).exists():
                raise FileNotFoundError(f"{source} is listed but missing")
            relative = f"data/{source.rsplit('/', 1)[1]}"
            local = staging / relative
            local.parent.mkdir(parents=True, exist_ok=True)
            published = prefix_join(args.publish_root, "tasks/" + relative.rsplit("/", 1)[1])
            with StoragePath(source).open("rb") as reader, StoragePath(published).open("wb") as writer:
                shutil.copyfileobj(reader, writer, length=1 << 24)
            with StoragePath(published).open("rb") as reader, local.open("wb") as writer:
                shutil.copyfileobj(reader, writer, length=1 << 24)
            if index % 20 == 0:
                print(f"staged {index}/{len(files)} files", flush=True)
        (staging / "README.md").write_text(readme)
        for name in ("manifest.json", "manifest.csv"):
            local = staging / name
            with StoragePath(prefix_join(args.publish_root, name)).open("rb") as reader, local.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
        api.upload_folder(
            folder_path=str(staging),
            repo_id=args.dataset,
            repo_type="dataset",
            commit_message="Publish the 10/05 SFT-mix seed tasks",
        )

    final = api.dataset_info(args.dataset)
    print(
        f"PUBLISH_OK dataset={args.dataset} private={final.private} sha={final.sha} "
        f"commit={args.commit} tasks={stats['total_tasks']}"
    )


if __name__ == "__main__":
    main()
