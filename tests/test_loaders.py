# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Loader tests on synthetic fixtures (never upstream items).

They pin the behaviors the release depends on: the prompt is the messages joined by a blank line,
a prompt that does not reproduce its stored hash is rejected, and each public benchmark's prompt
and item-id rules are applied exactly.
"""

import json
from pathlib import Path

import pytest

from plaideval.benchmarks import base, followbench, infobench, plaideval
from plaideval.benchmarks.base import Item, UpstreamMismatchError, sha256, verify


def write_jsonl(path: Path, rows: list) -> None:
    """Write rows as JSONL, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_prompt_joins_messages_with_blank_line():
    item = Item(
        item_id="u",
        benchmark="plaideval",
        messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
        verifiers=[],
    )
    assert item.prompt == "S\n\nU"


def test_verify_rejects_changed_and_missing_prompts():
    rows = [
        {"item_id": "a", "instruction_sha256": sha256("alpha")},
        {"item_id": "b", "instruction_sha256": sha256("beta")},
    ]
    verify("x", {"a": "alpha", "b": "beta"}, rows)
    with pytest.raises(UpstreamMismatchError):
        verify("x", {"a": "alpha", "b": "beta "}, rows)  # one trailing space is a different item
    with pytest.raises(UpstreamMismatchError):
        verify("x", {"a": "alpha"}, rows)


def test_plaideval_loader_checks_items_against_verifiers(tmp_path):
    messages = [{"role": "user", "content": "Write a haiku."}]
    item = {"item_id": "u1", "slice": "base", "messages": messages, "axes": {}, "defects": []}
    vrow = {
        "item_id": "u1",
        "instruction_sha256": sha256("Write a haiku."),
        "verifiers": [{"verifier_id": "u1:0"}],
    }
    write_jsonl(tmp_path / "plaideval" / "items.jsonl", [item])
    write_jsonl(tmp_path / "plaideval" / "verifiers.jsonl", [vrow])
    [loaded] = plaideval.load(data_dir=tmp_path)
    assert loaded.metadata["slice"] == "base" and loaded.verifiers == [{"verifier_id": "u1:0"}]
    write_jsonl(tmp_path / "plaideval" / "verifiers.jsonl", [{**vrow, "instruction_sha256": "0"}])
    with pytest.raises(UpstreamMismatchError):
        plaideval.load(data_dir=tmp_path)


def test_infobench_folds_input_after_a_blank_line():
    assert infobench.fold_instruction("Summarize.", "Text") == "Summarize.\n\nText"
    assert infobench.fold_instruction("Summarize.", "") == "Summarize."


def test_followbench_item_ids_are_file_stem_and_row_index(tmp_path, monkeypatch):
    files = {
        "data_en/b_constraints.json": [{"instruction": "B0"}],
        "data_en/a_constraints.json": [{"instruction": "A0"}, {"instruction": "A1"}],
    }
    for name, rows in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(followbench, "upstream_file", lambda up, name, token=None: tmp_path / name)
    prompts = followbench.build_prompts(
        {"files": list(files)},
        {"followbench-a_constraints-1", "followbench-b_constraints-0"},
    )
    assert prompts == {"followbench-a_constraints-1": "A1", "followbench-b_constraints-0": "B0"}


def test_default_data_dir_honors_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PLAIDEVAL_DATA", str(tmp_path))
    assert base.default_data_dir() == tmp_path
