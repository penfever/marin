# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Provenance of each 10/05 SFT store: upstream dataset pin, declared license, teacher, and harness.

Each store of the 10/05 mix names a Datakit chat source. A source's chain ends in a download step whose
hash attributes pin the upstream Hugging Face dataset and revision, so the pin is recoverable from the
registry. Three stores predate the current registry and carry their provenance explicitly below.

Licenses are the dataset card's declared license at the pinned revision, as reported by the Hugging
Face API on 2026-12-18. ``unspecified`` means the card declares no license. A multi-license tag list is
joined with ``+`` because the upstream cards assign different subsets to different licenses.
"""

from dataclasses import dataclass

from marin.datakit.sft_sources import all_sft_sources
from marin.execution.step_spec import StepSpec

# Declared licenses of the upstream datasets whose cards carry one.
DATASET_LICENSES: dict[str, str] = {
    "marin-community/openthoughts4-code-9168-prompts-glm-5.2-n4": "openmdw-1.1",
    "nvidia/Nemotron-Agentic-v1": "cc-by-4.0",
    "nvidia/Nemotron-Math-Proofs-v1": "cc-by-sa-4.0",
    "nvidia/Nemotron-Math-Proofs-v2": "cc-by-4.0",
    "nvidia/Nemotron-Math-v2": "cc-by-4.0 + cc-by-sa-4.0",
    "nvidia/Nemotron-SFT-ARC-AGI-v1": "apache-2.0 + cc-by-4.0 + mit",
    "nvidia/Nemotron-SFT-Agentic-v2": "cc-by-4.0 + apache-2.0 + mit",
    "nvidia/Nemotron-SFT-CUDA-v1": "cc-by-4.0",
    "nvidia/Nemotron-SFT-Competitive-Programming-v2": "cc-by-4.0 + odc-by + mit",
    "nvidia/Nemotron-SFT-Instruction-Following-Chat-v3": "odc-by + cc-by-4.0 + apache-2.0 + other",
    "nvidia/Nemotron-SFT-Math-v3": "cc-by-4.0 + cc-by-sa-4.0",
    "nvidia/Nemotron-SFT-Math-v4": "cc-by-4.0 + cc-by-sa-4.0",
    "nvidia/Nemotron-SFT-Multilingual-v1": "cc-by-4.0 + cc-by-sa-4.0",
    "nvidia/Nemotron-SFT-Multilingual-v2": "cc-by-4.0 + cc-by-sa-4.0",
    "nvidia/Nemotron-SFT-OpenCode-v1": "cc-by-4.0",
    "nvidia/Nemotron-SFT-SWE-v2": "cc-by-4.0 + apache-2.0 + mit + bsd-3-clause + bsd-2-clause",
    "nvidia/Nemotron-SFT-Safety-v1": "cc-by-4.0 + apache-2.0 + mit",
    "nvidia/Nemotron-SFT-Safety-v2": "cc-by-4.0 + apache-2.0 + mit",
    "nvidia/Nemotron-SFT-Science-v2": "cc-by-sa-4.0",
    "nvidia/Nemotron-SWE-v1": "cc-by-4.0",
    "nvidia/Nemotron-SpecializedDomains-Finance-v1": "cc-by-4.0",
    "nvidia/Open-SWE-Traces": "cc-by-4.0",
    "open-athena/agenttrove-glm53-compactions": "openmdw-1.1",
    "open-athena/synthetic-misconceptions-conversations": "other (OpenMDW 1.1)",
    "open-athena/wildchat-glm53-format-completions": "openmdw-1.1",
    "open-thoughts/AgentTrove": "apache-2.0",
}

UNSPECIFIED_LICENSES: frozenset[str] = frozenset(
    {"marin-community/glm-5.2-kernelgym-rollouts", "marin-community/identity-data"}
)
"""Datasets whose cards declare no license. The ``penfever/`` rollout cards also declare none."""

UNREADABLE_LICENSES: frozenset[str] = frozenset({"nvidia/Nemotron-SFT-Instruction-Following-Chat-v2"})
"""Gated upstream dataset whose card is not readable at the pinned revision."""

TEACHERS: dict[str, str] = {
    "minimax-m27-131k": "MiniMax-M2.7",
    "qwen35-122b-131k-opencode": "Qwen3.5-122B-A10B-FP8",
    "qwen35-122b-32k": "Qwen3.5-122B-A10B-FP8",
    "glm52-terminus2": "GLM-5.2",
}
"""Teacher recorded by each Penfever rollout cohort."""

PENFEVER_HARNESSES: dict[str, str] = {
    "qwen35-122b-131k-opencode": "opencode",
    "minimax-m27-131k": "terminus-2",
    "qwen35-122b-32k": "terminus-2",
    "glm52-terminus2": "terminus-2",
}
"""Harness that recorded each Penfever cohort, from the cohort's parser in ``penfever_rollouts``."""

OPEN_SWE_TEACHERS: dict[str, str] = {
    "minimax_m25": "MiniMax-M2.5",
    "qwen35_122b": "Qwen3.5-122B",
    "qwen36_27b": "Qwen3.6-27B",
    "deepseek_v4_flash": "DeepSeek-V4-Flash",
    "qwen38_27b": "Qwen3.8-27B",
}


@dataclass(frozen=True)
class StoreMeta:
    dataset: str
    revision: str
    license: str
    model: str = ""
    harness: str = ""
    notes: str = ""


def upstream_pin(step: StepSpec) -> tuple[str, str]:
    """The Hugging Face dataset and revision pinned by the deepest download step of a chain."""
    if "hf_dataset_id" in step.hash_attrs:
        return str(step.hash_attrs["hf_dataset_id"]), str(step.hash_attrs.get("revision", ""))
    if not step.deps:
        raise ValueError(f"{step.name} has no pinned upstream dataset")
    return upstream_pin(step.deps[0])


def license_for_dataset(dataset: str) -> str:
    if dataset in DATASET_LICENSES:
        return DATASET_LICENSES[dataset]
    if dataset in UNSPECIFIED_LICENSES or dataset.startswith("penfever/"):
        return "unspecified"
    if dataset in UNREADABLE_LICENSES:
        return "unresolved (upstream dataset card not readable at the pinned revision)"
    raise KeyError(f"{dataset} has no recorded license")


def _registry_meta(name: str, source) -> StoreMeta:
    dataset, revision = upstream_pin(source.chat_steps[0])
    model, harness, notes = "", "", ""
    if name.startswith("penfever-traces/"):
        cohort = name.split("/")[1]
        model, harness = TEACHERS[cohort], PENFEVER_HARNESSES[cohort]
        notes = "OT-Agent rollout cohort; dataset card declares no license"
    elif name.startswith("open_swe_traces/"):
        _, _, harness, model_key, _ = name.split("/")
        model, harness = OPEN_SWE_TEACHERS[model_key], harness
    elif name.startswith("nemotron_sft_v3/"):
        notes = "NVIDIA Nemotron SFT export; teacher model is not recorded per store"
    elif name == "agenttrove":
        model, harness = "mixed open-weight teachers", "terminus-2"
    elif name == "agenttrove-glm53-compactions":
        model, harness = "GLM-5.3", "terminus-2"
    elif name == "glm-5.2-kernelgym-rollouts":
        model, harness = "GLM-5.2-FP8", "kernelgym"
    elif name == "openthoughts4-code-glm-5.2-n4":
        model = "GLM-5.2"
    elif name == "wildchat-glm53-format-completions":
        model = "GLM-5.3"
    elif name == "synthetic-misconceptions-conversations":
        model = "GLM-5.3"
    return StoreMeta(dataset, revision, license_for_dataset(dataset), model, harness, notes)


EXTRA_PROVENANCE = {
    "identity-data": StoreMeta(
        dataset="marin-community/identity-data",
        revision="665ac6e",
        license="unspecified (dataset card asserts no license)",
        model="Marin identity assistant; GLM-5.2 user phrasing",
        notes="Marin-synthetic identity conversations; store predates the chat registry",
    ),
    "science-tool-use-conversations": StoreMeta(
        dataset="open-athena/science-tool-use-conversations",
        revision="unpinned",
        license="other (OpenMDW 1.1)",
        model="GLM-5.3",
        harness="shellsim",
        notes="Marin-synthetic science self-play; store predates the chat registry",
    ),
    "ultrachat-persona-conversations": StoreMeta(
        dataset="open-athena/ultrachat-persona-conversations",
        revision="unpinned",
        license="other (OpenMDW 1.1)",
        model="GLM-5.3",
        notes="Marin-synthetic persona chat; store predates the chat registry",
    ),
}


def store_metas(stores: list[str]) -> dict[str, StoreMeta]:
    """Provenance for every store, keyed by store name."""
    sources = all_sft_sources()
    metas: dict[str, StoreMeta] = {}
    for name in stores:
        if name in EXTRA_PROVENANCE:
            metas[name] = EXTRA_PROVENANCE[name]
        elif name in sources:
            metas[name] = _registry_meta(name, sources[name])
        else:
            raise KeyError(f"{name} has no registry source and no recorded provenance")
    return metas
