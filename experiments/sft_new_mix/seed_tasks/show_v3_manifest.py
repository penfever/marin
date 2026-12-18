# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the seed-task v3 manifest header, for checking this release's schema against it."""

import json

from rigging.filesystem.storage_path import StoragePath

V3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3/manifest.json"


def main() -> None:
    manifest = json.loads(StoragePath(V3).read_text())
    if isinstance(manifest, list):
        print("entries:", len(manifest))
        print("entry keys:", sorted(manifest[0]))
        print("first entry:", json.dumps(manifest[0])[:600])
        return
    print("top-level keys:", sorted(manifest))
    sources = manifest.get("sources") or manifest.get("stores") or []
    print("entries:", len(sources))
    if sources:
        print("entry keys:", sorted(sources[0]))
        print("first entry:", json.dumps(sources[0])[:600])


if __name__ == "__main__":
    main()
