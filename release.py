"""Identify a deployment from its application files, independently of Git metadata."""

from hashlib import sha256
from pathlib import Path


def build_id(root=Path(__file__).resolve().parent):
    files = [*root.glob("*.py"), *root.glob("examples/**/*.csv"), *root.glob("data/*.csv"), root / "requirements.txt"]
    files.extend([root / "portfolio.css", root / ".streamlit" / "config.toml"])
    files.extend(p for p in (root / "replay_ui").glob("player.*") if p.suffix in {".css", ".js", ".html"})
    files.extend(p for p in (root / "ui").iterdir() if p.suffix in {".css", ".js", ".mjs", ".html"})
    digest = sha256()
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:12]
