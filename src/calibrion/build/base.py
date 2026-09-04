"""Source and Generator: the component types of the build module."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar

from calibrion.component import Component
from calibrion.dataset import Row


class Source(ABC):
    """Raw material: yields text chunks a generator can ground rows in."""

    name: ClassVar[str]

    @abstractmethod
    def chunks(self) -> Iterable[str]: ...


class TextFilesSource(Source):
    name = "text_files"

    def __init__(self, folder: str | Path, patterns: tuple[str, ...] = ("*.md", "*.txt"),
                 max_chars: int = 2000):
        self.folder = Path(folder)
        self.patterns = patterns
        self.max_chars = max_chars

    def chunks(self) -> Iterable[str]:
        for pat in self.patterns:
            for p in sorted(self.folder.rglob(pat)):
                text = p.read_text(errors="ignore")
                for i in range(0, len(text), self.max_chars):
                    if chunk := text[i:i + self.max_chars].strip():
                        yield chunk


class JsonlSource(Source):
    """Existing rows as seed material, e.g. for augmentation."""

    name = "jsonl"

    def __init__(self, path: str | Path, field: str | None = None):
        self.path = Path(path)
        self.field = field

    def chunks(self) -> Iterable[str]:
        for line in self.path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                yield str(row[self.field]) if self.field else json.dumps(row, ensure_ascii=False)


class Generator(Component):
    """Turns source chunks plus a spec into training rows."""

    @abstractmethod
    def run(self, source: Source, spec: dict, n: int) -> Iterable[Row]: ...
