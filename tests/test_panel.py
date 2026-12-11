# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Judge panel tests: the shipped reference panel, environment expansion and strict validation."""

import re

import pytest

from plaideval.judge import PanelError, load_panel

URL_VARS = ("PLAIDEVAL_GPT_OSS_URL", "PLAIDEVAL_NEMOTRON_URL", "PLAIDEVAL_DEEPSEEK_URL")


@pytest.fixture
def endpoints(monkeypatch):
    """Set every reference judge's endpoint variable."""
    for i, var in enumerate(URL_VARS):
        monkeypatch.setenv(var, f"http://judge{i}.example:8000/v1")


def test_reference_panel(endpoints):
    """The reference panel is the paper's three judges, gpt-oss first, all at temperature 0."""
    panel = load_panel()
    assert [j.name for j in panel.judges] == [
        "gpt-oss-120b",
        "nemotron-3-super",
        "deepseek-v4-flash",
    ]
    assert panel.primary.name == "gpt-oss-120b"
    assert all((j.temperature, j.seed, j.max_tokens) == (0.0, 0, 8000) for j in panel.judges)
    deepseek = panel.judges[2]
    assert deepseek.extra_body == {"chat_template_kwargs": {"thinking": True}}
    assert panel.serve["gpt-oss-120b"]["max_model_len"] == 16384
    assert {panel.serve[n]["max_model_len"] for n in ("nemotron-3-super", "deepseek-v4-flash")} == {
        32768
    }


def test_endpoints_come_from_the_environment(endpoints):
    """Each judge's endpoint is its variable's value."""
    assert [j.base_url for j in load_panel().judges] == [
        "http://judge0.example:8000/v1",
        "http://judge1.example:8000/v1",
        "http://judge2.example:8000/v1",
    ]


def test_reference_panel_has_no_default_endpoints(endpoints, monkeypatch):
    """An unset endpoint stops loading and names the judge and the variable."""
    monkeypatch.delenv("PLAIDEVAL_NEMOTRON_URL")
    with pytest.raises(PanelError, match="nemotron-3-super.*PLAIDEVAL_NEMOTRON_URL"):
        load_panel()


def test_describe_records_no_keys(endpoints, monkeypatch):
    """The manifest view names the key's variable, never its value."""
    monkeypatch.setenv("PLAIDEVAL_GPT_OSS_KEY", "sk-secret-value")
    text = str(load_panel().describe())
    assert "sk-secret-value" not in text and "PLAIDEVAL_GPT_OSS_KEY" in text


@pytest.mark.parametrize(
    "body,needle",
    [
        ("judges: []\n", "non-empty"),
        ("judges:\n  - {name: a, model: m}\n", "missing ['base_url']"),
        ("judges:\n  - {name: a, model: m, base_url: u, temprature: 0}\n", "unknown keys"),
        (
            "judges:\n  - {name: a, model: m, base_url: u, sampling: {temp: 0}}\n",
            "sampling: unknown keys",
        ),
        (
            "judges:\n  - {name: a, model: m, base_url: u}\n  - {name: a, model: m, base_url: u}\n",
            "duplicate",
        ),
        ("judges:\n  - {name: a, model: m, base_url: '${NOT_SET_ANYWHERE}'}\n", "not set"),
    ],
    ids=["empty", "missing-url", "typo", "sampling-typo", "duplicate", "unset-variable"],
)
def test_malformed_panels_are_refused(tmp_path, monkeypatch, body, needle):
    """Typos and gaps fail loudly instead of falling back to defaults."""
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    path = tmp_path / "panel.yaml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(PanelError, match=re.escape(needle)):
        load_panel(path)
