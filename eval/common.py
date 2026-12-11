"""Shared eval helpers: pinned repos, question loading, run metadata."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
QUESTIONS = Path(__file__).resolve().parent / "questions.jsonl"

# Pinned commits (eval must not drift when upstream changes).
REPOS = {
    "requests": "https://github.com/psf/requests/tree/76dfda3dbbe33933fa68700320ad889a3b97aa6a",
    "click": "https://github.com/pallets/click/tree/656c391b60c93f2cb052967f7e9c66a8d678900d",
}
TYPES = ("lookup", "callers", "impact", "flow", "explain")
RELATIONSHIP = ("callers", "impact", "flow")


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_metadata() -> dict:
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
        except Exception:
            return None
    pkgs = {}
    for p in ("fastembed", "onnxruntime", "rank-bm25", "networkx", "numpy", "openai"):
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "python": sys.version.split()[0], "platform": platform.platform(), "packages": pkgs,
            "repos": REPOS}


def load_repos():
    from repograph.cli import load_dotenv
    from repograph.repo import load_or_index
    load_dotenv(ROOT / ".env")
    from repograph.retrieve import Retriever
    out = {}
    for name, url in REPOS.items():
        repo = load_or_index(url)
        out[name] = (repo, Retriever(repo))
    return out
