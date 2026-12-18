# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Provenance of each 10/05 SFT store: upstream dataset pin and declared license.

The 10/05 mix names a store per Datakit chat source. Each store's chain terminates in a download step
whose hash attributes pin the upstream Hugging Face dataset and revision, so that pin is recoverable
from the registry. Three stores predate the current registry and carry no chain; their provenance is
recorded explicitly below.
"""

from dataclasses import dataclass

from marin.datakit.sft_sources import all_sft_sources
from marin.execution.step_spec import StepSpec

# Declared license of each upstream dataset, read from the dataset card at the pinned revision.
# ``None`` marks a dataset whose card declares no license.
DATASET_LICENSES: dict[str, str | None] = {}

# Stores with no registry source (see ``KEPT_WITHOUT_IDENTITY`` in the 10/05 recipe).
EXTRA_PROVENANCE: dict[str, "Provenance"] = {}


@dataclass(frozen=True)
class Provenance:
    dataset: str
    revision: str
    license: str

    @property
    def qualified_license(self) -> str:
        return self.license


def upstream_pin(step: StepSpec) -> tuple[str, str]:
    """The Hugging Face dataset and revision pinned by the deepest download step of a chain."""
    if "hf_dataset_id" in step.hash_attrs:
        return str(step.hash_attrs["hf_dataset_id"]), str(step.hash_attrs.get("revision", ""))
    if not step.deps:
        raise ValueError(f"{step.name} has no pinned upstream dataset")
    return upstream_pin(step.deps[0])


def store_provenance(stores: list[str]) -> dict[str, Provenance]:
    sources = all_sft_sources()
    result: dict[str, Provenance] = {}
    for name in stores:
        if name in EXTRA_PROVENANCE:
            result[name] = EXTRA_PROVENANCE[name]
            continue
        try:
            source = sources[name]
        except KeyError:
            raise KeyError(f"{name} has no registry source and no recorded provenance") from None
        dataset, revision = upstream_pin(source.chat_steps[0])
        if dataset not in DATASET_LICENSES:
            raise KeyError(f"{dataset} has no recorded license")
        result[name] = Provenance(dataset, revision, DATASET_LICENSES[dataset] or "unspecified")
    return result
