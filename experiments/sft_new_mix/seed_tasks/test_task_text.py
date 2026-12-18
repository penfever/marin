# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from experiments.sft_new_mix.seed_tasks import task_text
from experiments.sft_new_mix.seed_tasks.extract import _leader, near_dedup


def _signatures(task: str, user: str) -> tuple[np.ndarray, np.ndarray]:
    return (
        task_text.minhash(task_text.word_ids(task_text.words(task))),
        task_text.minhash(task_text.word_ids(task_text.words(user))),
    )


def test_render_task_keeps_system_and_user_text_and_drops_the_reply():
    chat = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>Reasoning: /think\n### Tools\n"
        '<tools>\n{"name": "run"}\n</tools><|eot_id|>'
        "<|start_header_id|>user<|end_header_id|>\nFix the failing test.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\nDone.<|eot_id|>"
    )
    turns = task_text.split_turns(chat)
    assert [role for role, _ in turns] == ["system", "user", "assistant"]
    task = task_text.render_task(turns)
    assert "### Tools" in task and "Fix the failing test." in task
    assert "Done." not in task
    assert task_text.user_text(turns) == "Fix the failing test."


def test_assistant_token_offset_finds_the_header_sequence():
    tokens = np.array([1, 2, 3, 7, 8, 3, 7, 8, 9], dtype=np.int32)
    assert task_text.assistant_token_offset(tokens, [3, 7, 8]) == 2
    assert task_text.assistant_token_offset(tokens, [7, 8, 10]) is None
    assert task_text.assistant_token_offset(np.array([1, 2], dtype=np.int32), [3]) is None


def test_near_duplicates_need_both_signatures_to_agree():
    header = "You are a coding agent. " * 40
    first_task, first_user = f"{header}Fix the parser.", "Fix the parser."
    same_task, same_user = f"{header}FIX   the parser! ", "fix the parser"
    other_task, other_user = f"{header}Add a cache layer.", "Add a cache layer."
    ids = np.arange(3, dtype=np.int64)
    tasks = [first_task, same_task, other_task]
    users = [first_user, same_user, other_user]
    full = np.stack([_signatures(task, user)[0] for task, user in zip(tasks, users, strict=True)])
    user_sig = np.stack([_signatures(task, user)[1] for task, user in zip(tasks, users, strict=True)])
    representatives = near_dedup(ids, full, user_sig)
    assert representatives[0] == 0
    assert representatives[1] == 0, "whitespace and case differences are near-duplicates"
    assert representatives[2] == 2, "different user instructions stay distinct despite a shared header"


def test_exact_dedup_keeps_the_first_row_of_each_hash_group():
    hashes = np.array([b"a" * 16, b"b" * 16, b"a" * 16], dtype="S16").view(np.uint8).reshape(3, 16)
    global_ids = np.array([10, 11, 12], dtype=np.int64)
    kept, representatives = _leader(global_ids, hashes)
    assert kept.tolist() == [10, 11]
    assert representatives.tolist() == [10, 11, 10]
