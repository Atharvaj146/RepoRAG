"""Download a public GitHub repo as a zip (no git needed) and keep its .py files.

The zip is read in memory and never extracted to disk, so archive paths can't
escape the data directory. Sources are only parsed with `ast`, never executed.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

MAX_FILES = 300
MAX_FILE_BYTES = 400_000
SKIP_DIRS = {"tests", "test", "testing", "docs", "doc", "examples", "example", "benchmarks",
             "build", "dist", "site-packages", "node_modules", ".github", "venv", ".venv"}
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_URL_RE = re.compile(r"github\.com[/:]([\w.-]+)/([\w.-]+?)(?:\.git)?(?:/tree/([^/\s?#]+))?/?(?:[?#].*)?$")


@dataclass
class RepoSource:
    owner: str
    name: str
    sha: str
    files: dict[str, str]  # repo-relative path -> source
    readme: str

    @property
    def key(self) -> str:
        return f"{self.owner}__{self.name}@{self.sha[:12]}"

    @property
    def url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}"


def parse_github_url(url: str) -> tuple[str, str, str]:
    """Return (owner, repo, ref). ref defaults to HEAD."""
    m = _URL_RE.search(url.strip())
    if not m:
        raise ValueError(f"Not a GitHub repo URL: {url!r}")
    return m.group(1), m.group(2), m.group(3) or "HEAD"


def resolve_sha(owner: str, name: str, ref: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    # 1) git smart-HTTP ref advertisement (what `git ls-remote` uses; no API rate limit)
    try:
        r = requests.get(f"https://github.com/{owner}/{name}.git/info/refs",
                         params={"service": "git-upload-pack"}, timeout=20)
        if r.status_code == 200:
            refs = {name_: sha for sha, name_ in re.findall(r"([0-9a-f]{40}) ([^\x00\n]+)", r.text)}
            for cand in ("HEAD",) if ref == "HEAD" else (f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}",
                                                         f"refs/tags/{ref}"):
                if cand in refs:
                    return refs[cand]
        elif r.status_code in (401, 404):
            raise ValueError(f"Repo not found or private: {owner}/{name}")
    except requests.RequestException:
        pass
    # 2) REST API fallback
    r = requests.get(
        f"https://api.github.com/repos/{owner}/{name}/commits/{ref}",
        headers={"Accept": "application/vnd.github.sha"},
        timeout=20,
    )
    if r.status_code == 200 and re.fullmatch(r"[0-9a-f]{40}", r.text.strip()):
        return r.text.strip()
    if r.status_code == 404:
        raise ValueError(f"Repo or ref not found: {owner}/{name}@{ref}")
    # Rate-limited or API down: fall back to the ref itself (cache key is then the ref name).
    return ref


_SAFE_PATH = re.compile(r"[\w./-]+")  # repo content is untrusted: keep plain paths only


def _skip(path: str) -> bool:
    if not _SAFE_PATH.fullmatch(path) or ".." in path:
        return True
    parts = path.split("/")
    if any(p in SKIP_DIRS or p.startswith(".") for p in parts[:-1]):
        return True
    fname = parts[-1]
    return fname.startswith("test_") or fname.endswith("_test.py") or fname == "conftest.py" or fname == "setup.py"


def select_py_files(paths: list[str]) -> list[str]:
    """Keep non-test .py files, shallowest first, capped at MAX_FILES."""
    keep = [p for p in paths if p.endswith(".py") and not _skip(p)]
    keep.sort(key=lambda p: (p.count("/"), p))
    return keep[:MAX_FILES]


def download_repo(url: str, sha: str | None = None) -> RepoSource:
    owner, name, ref = parse_github_url(url)
    sha = sha or resolve_sha(owner, name, ref)
    cache = DATA_DIR / f"{owner}__{name}@{sha[:12]}" / "source.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        return RepoSource(owner, name, sha, d["files"], d["readme"])

    r = requests.get(f"https://codeload.github.com/{owner}/{name}/zip/{sha}", timeout=120)
    r.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    members = {}
    for info in zf.infolist():
        if info.is_dir() or "/" not in info.filename:
            continue
        rel = info.filename.split("/", 1)[1]  # strip "<repo>-<sha>/" prefix
        members[rel] = info

    files: dict[str, str] = {}
    for rel in select_py_files(list(members)):
        info = members[rel]
        if info.file_size > MAX_FILE_BYTES:
            continue
        files[rel] = zf.read(info).decode("utf-8", errors="replace")

    readme = ""
    for cand in sorted(members, key=len):
        if "/" not in cand and cand.lower().startswith("readme"):
            readme = zf.read(members[cand]).decode("utf-8", errors="replace")[:20_000]
            break

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"files": files, "readme": readme}), encoding="utf-8")
    return RepoSource(owner, name, sha, files, readme)
