# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Judge panels: which judges score, in which order, with which settings.

A panel file (YAML) lists judges; the first is the primary, which breaks vote ties. The reference
panel that defines PLAIDEval scores ships with the package (:data:`REFERENCE_PANEL`). A panel file
is validated strictly: an unknown key is an error, so a typo cannot silently fall back to a
default.

A judge's ``base_url`` may reference an environment variable as ``${NAME}`` (or
``${NAME:-default}``), so the same file works on any machine: endpoints are not part of the
protocol. The reference panel sets no defaults, so every judge's endpoint must be provided.
"""

import os
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Optional, Union

import yaml

from .client import JudgeConfig

#: The reference panel shipped with the package.
REFERENCE_PANEL = resources.files("plaideval.judge") / "reference.yaml"

_JUDGE_KEYS = {"name", "model", "base_url", "api_key_env", "sampling", "serve", "client"}
_SAMPLING_KEYS = {"temperature", "seed", "max_tokens", "extra_body", "token_limit_param"}
_CLIENT_KEYS = {"max_concurrent", "timeout", "max_transport_retries"}
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class PanelError(ValueError):
    """A panel file is malformed."""


@dataclass(frozen=True)
class Panel:
    """A judge panel.

    Attributes:
        judges: The judges' client settings, primary first.
        serve: ``{judge name: serving notes}`` as recorded in the file (informational: how the
            reference servers ran, e.g. ``max_model_len``).
        source: The file the panel was read from.
    """

    judges: tuple
    serve: dict = field(default_factory=dict)
    source: str = ""

    @property
    def primary(self) -> JudgeConfig:
        """The judge that breaks vote ties."""
        return self.judges[0]

    def describe(self) -> dict:
        """The panel as plain data for a scoring manifest (no API keys: only their variables).

        Returns:
            ``{"source", "judges": [...]}`` with each judge as :meth:`describe_judge` gives it.
        """
        return {"source": self.source, "judges": [self.describe_judge(j.name) for j in self.judges]}

    def describe_judge(self, name: str) -> dict:
        """One judge as plain data for a scoring manifest (no API key: only its variable).

        Args:
            name: The judge's name.

        Returns:
            The judge's model, endpoint, sampling, client settings and serving notes.

        Raises:
            KeyError: If the panel has no judge of that name.
        """
        j = next((j for j in self.judges if j.name == name), None)
        if j is None:
            raise KeyError(name)
        return {
            "name": j.name,
            "model": j.model,
            "base_url": j.base_url,
            "api_key_env": j.api_key_env,
            "temperature": j.temperature,
            "seed": j.seed,
            "max_tokens": j.max_tokens,
            "extra_body": j.extra_body,
            "token_limit_param": j.token_limit_param,
            "client": {
                "max_concurrent": j.max_concurrent,
                "timeout": j.timeout,
                "max_transport_retries": j.max_transport_retries,
            },
            "serve": self.serve.get(j.name, {}),
        }


def _expand(value: str) -> str:
    """Replace ``${NAME}`` and ``${NAME:-default}`` with environment values.

    Raises:
        PanelError: If a variable without a default is unset.
    """

    def sub(m: re.Match) -> str:
        name, default = m.group(1), m.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise PanelError(f"environment variable {name} is not set and has no default")

    return _ENV_REF.sub(sub, value)


def _expand_base_url(where: str, name: str, value: str) -> str:
    """Expand a judge's ``base_url``, naming the judge and the variable if it is unset."""
    try:
        return _expand(value)
    except PanelError as e:
        raise PanelError(
            f"{where} ({name}): base_url needs a value: {e}. Set it to the judge's "
            "OpenAI-compatible endpoint, e.g. http://<host>:<port>/v1"
        ) from None


def _check_keys(where: str, mapping, allowed: set) -> dict:
    """Reject a non-mapping or unknown keys."""
    if not isinstance(mapping, dict):
        raise PanelError(f"{where} must be a mapping")
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise PanelError(f"{where}: unknown keys {unknown} (allowed: {sorted(allowed)})")
    return mapping


def load_panel(path: Optional[Union[str, Path]] = None) -> Panel:
    """Read a panel file.

    Args:
        path: A panel YAML file; the reference panel when omitted.

    Returns:
        The panel.

    Raises:
        PanelError: If the file is malformed: no judges, duplicate names, a missing ``name``,
            ``model`` or ``base_url``, or an unknown key anywhere.
    """
    source = Path(path) if path is not None else REFERENCE_PANEL
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    _check_keys("panel", data, {"schema_version", "judges"})
    rows = data.get("judges")
    if not isinstance(rows, list) or not rows:
        raise PanelError("panel: 'judges' must be a non-empty list")
    judges, serve = [], {}
    for i, row in enumerate(rows):
        where = f"judges[{i}]"
        _check_keys(where, row, _JUDGE_KEYS)
        missing = [k for k in ("name", "model", "base_url") if not row.get(k)]
        if missing:
            raise PanelError(f"{where}: missing {missing}")
        sampling = _check_keys(f"{where}.sampling", row.get("sampling") or {}, _SAMPLING_KEYS)
        client = _check_keys(f"{where}.client", row.get("client") or {}, _CLIENT_KEYS)
        name = str(row["name"])
        if name in serve:
            raise PanelError(f"{where}: duplicate judge name {name!r}")
        serve[name] = dict(row.get("serve") or {})
        judges.append(
            JudgeConfig(
                name=name,
                model=str(row["model"]),
                base_url=_expand_base_url(where, name, str(row["base_url"])),
                api_key_env=str(row.get("api_key_env") or "OPENAI_API_KEY"),
                temperature=sampling.get("temperature", 0.0),
                max_tokens=sampling.get("max_tokens", 8000),
                seed=sampling.get("seed", 0),
                extra_body=dict(sampling.get("extra_body") or {}),
                token_limit_param=sampling.get("token_limit_param", "max_tokens"),
                **client,
            )
        )
    return Panel(judges=tuple(judges), serve=serve, source=str(source))
