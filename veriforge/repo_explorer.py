"""Lightweight agent tools for exploring large repositories without loading everything into the prompt.

The pipeline first builds a file tree and short excerpts. Nodes can later request specific files
via the explorer if needed. This keeps free/small models usable on big codebases.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional


class RepoExplorer:
    """In-memory explorer over a dict of path -> content (or a real filesystem root)."""

    def __init__(self, source_files: Dict[str, str] | None = None, root: str | Path | None = None):
        self.source_files = source_files or {}
        self.root = Path(root) if root else None

    def list_files(self, prefix: str = "", limit: int = 200) -> List[str]:
        if self.source_files:
            paths = sorted(self.source_files.keys())
        elif self.root and self.root.is_dir():
            paths = []
            for p in self.root.rglob("*"):
                if p.is_file() and not any(part.startswith(".") for part in p.parts):
                    paths.append(str(p.relative_to(self.root)))
            paths.sort()
        else:
            paths = []
        if prefix:
            paths = [p for p in paths if p.startswith(prefix)]
        return paths[:limit]

    def read_file(self, path: str, max_chars: int = 8000) -> str:
        if path in self.source_files:
            content = self.source_files[path]
        elif self.root:
            full = self.root / path
            if not full.is_file():
                return f"[file not found: {path}]"
            content = full.read_text(errors="replace")
        else:
            return f"[file not found: {path}]"
        if len(content) > max_chars:
            return content[:max_chars] + f"\n... [truncated, {len(content)} chars total]"
        return content

    def search(self, query: str, limit: int = 30) -> List[str]:
        hits = []
        q = query.lower()
        for path, content in self.source_files.items():
            if q in path.lower() or q in content.lower():
                hits.append(path)
                if len(hits) >= limit:
                    break
        return hits

    def summary(self, max_files: int = 100) -> str:
        files = self.list_files(limit=max_files)
        lines = [f"- {f}" for f in files]
        if len(self.list_files(limit=max_files + 1)) > max_files:
            lines.append(f"... and more ({len(self.source_files) if self.source_files else 'many'} total)")
        return "Repository file tree (partial):\n" + "\n".join(lines)
