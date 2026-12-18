# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify a published seed-task release: private dataset, file inventory, README, and row schema."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.storage_path import StoragePath, prefix_join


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="open-athena/sft-1005-seed-tasks")
    parser.add_argument("--publish-root", required=True)
    args = parser.parse_args()
    api = HfApi(token=get_token())
    info = api.dataset_info(args.dataset, files_metadata=True)
    assert info.private is True, "dataset is public"
    files = {sibling.rfilename: sibling.size or 0 for sibling in info.siblings}
    total = sum(files.values())
    print(f"dataset={args.dataset} private={info.private} sha={info.sha} files={len(files)} bytes={total}")
    print("data files", sum(1 for name in files if name.startswith("data/")))

    manifest = json.loads(StoragePath(prefix_join(args.publish_root, "manifest.json")).read_text())
    print(
        "manifest",
        {key: manifest[key] for key in ("total_conversations", "total_tasks", "exact_duplicates", "near_duplicates")},
    )
    entries = [row for row in manifest["stores"] if row["file"]]
    print("manifest stores with files", len(entries))

    readme = Path(hf_hub_download(args.dataset, "README.md", repo_type="dataset", token=get_token())).read_text()
    print("README chars", len(readme))
    print("README starts:", readme[:200].replace("\n", " | "))
    print("README has per-store table:", "| store | conversations" in readme)
    print("README samples:", readme.count("\n~~~~"))
    print("README store descriptions:", readme.count("Upstream `"), "upstream lines")
    assert "Terminal agent rollouts" in readme and "OT-Agent cohort" in readme

    rows = 0
    for entry in entries:
        with StoragePath(entry["file"]).open("rb") as stream:
            rows += pq.ParquetFile(stream).metadata.num_rows
    print("parquet rows in publish root", rows)
    assert rows == manifest["total_tasks"], (rows, manifest["total_tasks"])

    with tempfile.TemporaryDirectory() as directory:
        target = hf_hub_download(
            args.dataset, "data/agenttrove.parquet", repo_type="dataset", token=get_token(), local_dir=directory
        )
        table = pq.read_table(target)
        print("agenttrove rows", table.num_rows, "columns", table.column_names)
        print("first task prefix:", table["TASK"][0].as_py()[:300].replace("\n", " | "))
        print("sources distinct", len(set(table["SOURCE"].to_pylist())))
        print("licenses", sorted(set(table["LICENSE"].to_pylist())))


if __name__ == "__main__":
    main()
