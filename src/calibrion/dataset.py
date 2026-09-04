"""The Dataset object every operation takes and returns."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from calibrion.findings import RepairLog, Report

Row = dict[str, Any]
ID_FIELD = "_id"

# Column-name conventions we recognise, in priority order.
_PROMPT_NAMES = ("prompt", "instruction", "question", "input", "query")
_RESPONSE_NAMES = ("response", "output", "answer", "completion", "target")
_CHOSEN_NAMES = ("chosen",)
_REJECTED_NAMES = ("rejected",)
_MESSAGES_NAMES = ("messages", "conversations", "conversation")
_TEXT_NAMES = ("text", "content", "document")


@dataclass(frozen=True)
class Schema:
    """Which columns carry what. Detected once from the first row, overridable.

    kind is one of: "sft" (prompt/response), "preference" (chosen/rejected),
    "chat" (a messages list), "text" (a single text field), or "unknown".
    """

    kind: str = "unknown"
    prompt: str | None = None
    response: str | None = None
    chosen: str | None = None
    rejected: str | None = None
    messages: str | None = None
    text: str | None = None

    @classmethod
    def detect(cls, row: Row) -> Schema:
        keys = {k.lower(): k for k in row}

        def pick(names: tuple[str, ...]) -> str | None:
            for n in names:
                if n in keys:
                    return keys[n]
            return None

        messages = pick(_MESSAGES_NAMES)
        chosen, rejected = pick(_CHOSEN_NAMES), pick(_REJECTED_NAMES)
        prompt, response = pick(_PROMPT_NAMES), pick(_RESPONSE_NAMES)
        text = pick(_TEXT_NAMES)

        if chosen and rejected:
            return cls(kind="preference", prompt=prompt, chosen=chosen, rejected=rejected)
        if messages and isinstance(row.get(messages), list):
            return cls(kind="chat", messages=messages)
        if prompt and response:
            return cls(kind="sft", prompt=prompt, response=response)
        if text:
            return cls(kind="text", text=text)
        return cls(kind="unknown")

    def content_fields(self) -> list[str]:
        """Fields that carry training content, used for duplicates, lengths, etc."""
        return [f for f in (self.prompt, self.response, self.chosen, self.rejected,
                            self.messages, self.text) if f]

    def response_fields(self) -> list[str]:
        """Fields that a model is trained to produce."""
        return [f for f in (self.response, self.chosen, self.rejected) if f]


def _row_text(row: Row, field: str) -> str:
    """Flatten a field to a string. Chat messages become 'role: content' lines."""
    v = row.get(field)
    if v is None:
        return ""
    if isinstance(v, list):
        parts = []
        for m in v:
            if isinstance(m, dict):
                parts.append(f"{m.get('role', '?')}: {m.get('content', '')}")
            else:
                parts.append(str(m))
        return "\n".join(parts)
    return str(v)


class Dataset:
    """An immutable list of rows with a detected schema.

    Rows are plain dicts. Each row carries a stable `_id` so findings and repair
    logs can reference rows after filtering. Operations return new Datasets.
    """

    def __init__(self, rows: Iterable[Row], schema: Schema | None = None,
                 name: str | None = None):
        self._rows: list[Row] = [self._with_id(r, i) for i, r in enumerate(rows)]
        self.schema = schema or (Schema.detect(self._rows[0]) if self._rows else Schema())
        self.name = name or "dataset"

    @staticmethod
    def _with_id(row: Row, index: int) -> Row:
        """Stable id: hash of position plus content, so the same file always yields
        the same ids and a saved Report still matches after a reload. Duplicate rows
        get distinct ids because the position is part of the hash."""
        if ID_FIELD in row:
            return row
        payload = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha1(f"{index}\x1f{payload}".encode()).hexdigest()[:12]
        return {ID_FIELD: digest, **row}

    # ---- constructors -------------------------------------------------

    @classmethod
    def from_list(cls, rows: Iterable[Row], **kw) -> Dataset:
        return cls(rows, **kw)

    @classmethod
    def from_jsonl(cls, path: str | Path, limit: int | None = None, **kw) -> Dataset:
        path = Path(path)
        rows: list[Row] = []
        with path.open() as f:
            if path.suffix == ".json":
                data = json.load(f)
                rows = data if isinstance(data, list) else data.get("data", [])
            else:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
                    if limit and len(rows) >= limit:
                        break
        kw.setdefault("name", path.stem)
        return cls(rows[:limit] if limit else rows, **kw)

    @classmethod
    def from_hf(cls, repo: str, split: str = "train", limit: int | None = None,
                config: str | None = None, **kw) -> Dataset:
        """Load from the Hugging Face Hub. Requires `pip install calibrion[hf]`."""
        try:
            from datasets import load_dataset
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'calibrion[hf]' to load Hugging Face datasets") from e
        hf = load_dataset(repo, config, split=split)
        if limit:
            hf = hf.select(range(min(limit, len(hf))))
        kw.setdefault("name", repo)
        return cls((dict(r) for r in hf), **kw)

    # ---- exporters ----------------------------------------------------

    def to_jsonl(self, path: str | Path, keep_ids: bool = False) -> Path:
        path = Path(path)
        with path.open("w") as f:
            for r in self._rows:
                out = r if keep_ids else {k: v for k, v in r.items() if k != ID_FIELD}
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
        return path

    def to_hf(self):
        """Return a `datasets.Dataset`. Requires `pip install calibrion[hf]`."""
        from datasets import Dataset as HFDataset

        return HFDataset.from_list(self._rows)

    # ---- container protocol ------------------------------------------

    @property
    def rows(self) -> list[Row]:
        return self._rows

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self) -> Iterator[Row]:
        return iter(self._rows)

    def __getitem__(self, i: int | slice) -> Row | Dataset:
        if isinstance(i, slice):
            return self._derive(self._rows[i])
        return self._rows[i]

    def __repr__(self) -> str:
        return f"Dataset(name={self.name!r}, rows={len(self)}, kind={self.schema.kind!r})"

    def ids(self) -> list[str]:
        return [r[ID_FIELD] for r in self._rows]

    def by_id(self) -> dict[str, Row]:
        return {r[ID_FIELD]: r for r in self._rows}

    def text(self, row: Row, field: str) -> str:
        return _row_text(row, field)

    # ---- transforms (all return new Datasets) -------------------------

    def _derive(self, rows: Iterable[Row], suffix: str | None = None) -> Dataset:
        # Rows already carry ids, so derived datasets keep them: findings stay valid.
        name = f"{self.name}:{suffix}" if suffix else self.name
        return Dataset(rows, schema=self.schema, name=name)

    def with_schema(self, **fields) -> Dataset:
        return Dataset(self._rows, schema=replace(self.schema, **fields), name=self.name)

    def filter(self, pred: Callable[[Row], bool]) -> Dataset:
        return self._derive(r for r in self._rows if pred(r))

    def map(self, fn: Callable[[Row], Row]) -> Dataset:
        return self._derive(fn(dict(r)) for r in self._rows)

    def drop(self, ids: Iterable[str]) -> Dataset:
        ids = set(ids)
        return self._derive(r for r in self._rows if r[ID_FIELD] not in ids)

    def select(self, ids: Iterable[str]) -> Dataset:
        ids = set(ids)
        return self._derive(r for r in self._rows if r[ID_FIELD] in ids)

    def sample(self, n: int, seed: int = 0) -> Dataset:
        rng = random.Random(seed)
        return self._derive(rng.sample(self._rows, min(n, len(self._rows))), "sample")

    # ---- operations ----------------------------------------------------

    def quality(self, checks: list | None = None, backend: str | None = None, **kw) -> Report:
        from calibrion.quality import run

        return run(self, checks=checks, backend=backend, **kw)

    def repair(self, report: Report, fixes: list | None = None,
               backend: str | None = None, **kw) -> tuple[Dataset, RepairLog]:
        from calibrion.repair import run

        return run(self, report, fixes=fixes, backend=backend, **kw)

    def adapt(self, query: str | None = None, examples: list[Row] | None = None,
              selector=None, k: int | None = None, threshold: float | None = None,
              backend: str | None = None, **kw) -> Dataset:
        from calibrion.adapt import run

        return run(self, query=query, examples=examples, selector=selector, k=k,
                   threshold=threshold, backend=backend, **kw)
