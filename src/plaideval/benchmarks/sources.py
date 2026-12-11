# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""Fetch upstream benchmark files at a pinned revision.

Hugging Face files go through the Hugging Face cache (``huggingface_hub``). GitHub files are read
from ``raw.githubusercontent.com`` at a commit and cached under :func:`base.cache_dir`. Nothing is
ever fetched from a moving branch: every call names an exact revision.
"""

import fnmatch
import urllib.request
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi, hf_hub_download

from .base import cache_dir


def hf_file(repo: str, filename: str, revision: str, token: Optional[str] = None) -> Path:
    """Download one file of a Hugging Face dataset at a revision.

    Args:
        repo: Dataset repository id, e.g. ``allenai/IFBench_test``.
        filename: Path inside the repository.
        revision: Commit hash.
        token: Hugging Face token (gated datasets only).

    Returns:
        Local path of the cached file.
    """
    return Path(
        hf_hub_download(repo, filename, repo_type="dataset", revision=revision, token=token)
    )


def hf_files(repo: str, pattern: str, revision: str, token: Optional[str] = None) -> list:
    """Download every file of a Hugging Face dataset revision that matches a glob pattern.

    Args:
        repo: Dataset repository id.
        pattern: ``fnmatch`` pattern over repository paths, e.g. ``data/train-*.parquet``.
        revision: Commit hash.
        token: Hugging Face token (gated datasets only).

    Returns:
        Local paths, sorted by repository path.
    """
    names = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision, token=token)
    return [hf_file(repo, n, revision, token) for n in sorted(fnmatch.filter(names, pattern))]


def github_file(repo: str, path: str, revision: str) -> Path:
    """Download one file of a GitHub repository at a commit, with a local cache.

    Args:
        repo: ``owner/name``.
        path: Path inside the repository.
        revision: Commit hash.

    Returns:
        Local path of the cached file.
    """
    local = cache_dir() / "github" / repo / revision / path
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()
        # Write atomically so an interrupted download never leaves a truncated cache entry.
        tmp = local.with_suffix(local.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(local)
    return local


def upstream_file(upstream: dict, path: str, token: Optional[str] = None) -> Path:
    """Fetch one file named in a manifest's ``upstream`` object.

    Args:
        upstream: The manifest's ``upstream`` object (``source``, ``repo``, ``revision``).
        path: Path inside the upstream repository.
        token: Hugging Face token (gated datasets only).

    Returns:
        Local path of the cached file.

    Raises:
        ValueError: If the source type is unknown.
    """
    if upstream["source"] == "huggingface":
        return hf_file(upstream["repo"], path, upstream["revision"], token)
    if upstream["source"] == "github":
        return github_file(upstream["repo"], path, upstream["revision"])
    raise ValueError(f"unknown upstream source {upstream['source']!r}")
