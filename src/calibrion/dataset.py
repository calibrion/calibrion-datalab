"""The Dataset object every operation takes and returns.

Rows are stored as an Arrow table through the Hugging Face `datasets` library,
whatever their source: a local JSONL, CSV, or Parquet file, a Python list, a
pandas DataFrame, or a Hub repo. Large files are memory-mapped, not loaded.
"""

from __future__ import annotations

import contextlib
import random
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import datasets as hfd
import numpy as np

if TYPE_CHECKING:
    from calibrion.findings import RepairLog, Report

Row = dict[str, Any]
ID_FIELD = "_id"

_PROMPT_NAMES = ("prompt", "instruction", "question", "input", "query")
_RESPONSE_NAMES = ("response", "output", "answer", "completion", "target")
_CHOSEN_NAMES = ("chosen",)
_REJECTED_NAMES = ("rejected",)
_MESSAGES_NAMES = ("messages", "conversations", "conversation")
_TEXT_NAMES = ("text", "content", "document")
_LOADERS = {".jsonl": "json", ".json": "json", ".csv": "csv", ".parquet": "parquet"}


@contextlib.contextmanager
def _quiet():
    """Silence `datasets` progress bars for internal filter/map calls without
    changing the user's global setting."""
    was_on = hfd.is_progress_bar_enabled()
    if was_on:
        hfd.disable_progress_bars()
    try:
        yield
    finally:
        if was_on:
            hfd.enable_progress_bars()


@dataclass(frozen=True)
class Schema:
    """Which columns carry what. Detected once from the first row, overridable.

    kind is one of "sft", "preference", "chat", "text", or "unknown".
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
            return next((keys[n] for n in names if n in keys), None)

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
        """Fields that carry training content: used for duplicates, lengths, etc."""
        return [f for f in (self.prompt, self.response, self.chosen, self.rejected,
                            self.messages, self.text) if f]

    def response_fields(self) -> list[str]:
        """Fields a model is trained to produce."""
        return [f for f in (self.response, self.chosen, self.rejected) if f]


def flatten(v: Any) -> str:
    """Flatten a cell to a string. Chat messages become 'role: content' lines."""
    if v is None:
        return ""
    if isinstance(v, list):
        return "\n".join(
            f"{m.get('role', '?')}: {m.get('content', '')}" if isinstance(m, dict) else str(m)
            for m in v
        )
    return str(v)


class Dataset:
    """An immutable, Arrow-backed table of rows with a detected schema.

    Every row carries a stable string `_id` (its original position) so findings
    and repair logs stay valid after filtering. Operations return new Datasets.
    """

    def __init__(self, data: hfd.Dataset | Iterable[Row], schema: Schema | None = None,
                 name: str | None = None):
        if not isinstance(data, hfd.Dataset):
            data = hfd.Dataset.from_list(list(data))
        self._data = self._with_ids(data)
        self.schema = schema or (Schema.detect(self._data[0]) if len(self._data) else Schema())
        self.name = name or "dataset"

    @staticmethod
    def _with_ids(data: hfd.Dataset) -> hfd.Dataset:
        if ID_FIELD in data.column_names or len(data) == 0:
            return data
        ids = np.arange(len(data)).astype(str)  # vectorised, no Python loop
        return data.add_column(ID_FIELD, ids)

    # ---- constructors -------------------------------------------------

    @classmethod
    def from_list(cls, rows: Iterable[Row], **kw) -> Dataset:
        return cls(rows, **kw)

    @classmethod
    def from_file(cls, path: str | Path, limit: int | None = None, **kw) -> Dataset:
        """JSONL, JSON, CSV, or Parquet, chosen by extension."""
        path = Path(path)
        loader = _LOADERS.get(path.suffix.lower())
        if loader is None:
            raise ValueError(f"Unsupported file type {path.suffix!r}; use jsonl, json, csv, parquet")
        data = hfd.load_dataset(loader, data_files=str(path), split="train")
        if limit:
            data = data.select(range(min(limit, len(data))))
        kw.setdefault("name", path.stem)
        return cls(data, **kw)

    from_jsonl = from_file
    from_parquet = from_file
    from_csv = from_file

    @classmethod
    def from_hf(cls, repo: str, split: str = "train", limit: int | None = None,
                config: str | None = None, **kw) -> Dataset:
        """Load from the Hugging Face Hub."""
        data = hfd.load_dataset(repo, config, split=split)
        if limit:
            data = data.select(range(min(limit, len(data))))
        kw.setdefault("name", repo)
        return cls(data, **kw)

    @classmethod
    def from_pandas(cls, df, **kw) -> Dataset:
        return cls(hfd.Dataset.from_pandas(df, preserve_index=False), **kw)

    # ---- exporters ----------------------------------------------------

    def _export_table(self, keep_ids: bool) -> hfd.Dataset:
        return self._data if keep_ids else self._data.remove_columns([ID_FIELD])

    def to_jsonl(self, path: str | Path, keep_ids: bool = False) -> Path:
        path = Path(path)
        self._export_table(keep_ids).to_json(str(path), lines=True, force_ascii=False)
        return path

    def to_parquet(self, path: str | Path, keep_ids: bool = False) -> Path:
        path = Path(path)
        self._export_table(keep_ids).to_parquet(str(path))
        return path

    def to_hf(self, keep_ids: bool = False) -> hfd.Dataset:
        return self._export_table(keep_ids)

    def to_pandas(self, keep_ids: bool = False):
        return self._export_table(keep_ids).to_pandas()

    def to_list(self, keep_ids: bool = False) -> list[Row]:
        return self._export_table(keep_ids).to_list()

    # ---- container protocol ------------------------------------------

    @property
    def rows(self) -> list[Row]:
        """All rows as dicts. Materialises the table; use iteration for large data."""
        return self._data.to_list()

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[Row]:
        return iter(self._data)

    def __getitem__(self, i: int | slice) -> Row | Dataset:
        if isinstance(i, slice):
            return self._derive(self._data.select(range(*i.indices(len(self)))))
        return self._data[i]

    def __repr__(self) -> str:
        return f"Dataset(name={self.name!r}, rows={len(self)}, kind={self.schema.kind!r})"

    def ids(self) -> list[str]:
        return list(self._data[ID_FIELD]) if len(self) else []

    def column(self, name: str) -> list[Any]:
        return list(self._data[name])

    def text(self, row: Row, field: str) -> str:
        return flatten(row.get(field))

    # ---- transforms (all return new Datasets) -------------------------

    def _derive(self, data: hfd.Dataset, suffix: str | None = None) -> Dataset:
        name = f"{self.name}:{suffix}" if suffix else self.name
        return Dataset(data, schema=self.schema, name=name)

    def with_schema(self, **fields) -> Dataset:
        return Dataset(self._data, schema=replace(self.schema, **fields), name=self.name)

    def filter(self, pred: Callable[[Row], bool]) -> Dataset:
        with _quiet():
            return self._derive(self._data.filter(pred))

    def map(self, fn: Callable[[Row], Row]) -> Dataset:
        with _quiet():
            return self._derive(self._data.map(fn))

    def take(self, indices: Iterable[int]) -> Dataset:
        """Rows at these positions, in this order."""
        return self._derive(self._data.select(list(indices)))

    def drop(self, ids: Iterable[str]) -> Dataset:
        ids = set(ids)
        if not ids:
            return self
        with _quiet():
            return self._derive(self._data.filter(
                lambda batch: [i not in ids for i in batch[ID_FIELD]], batched=True))

    def select(self, ids: Iterable[str]) -> Dataset:
        ids = set(ids)
        with _quiet():
            return self._derive(self._data.filter(
                lambda batch: [i in ids for i in batch[ID_FIELD]], batched=True))

    def sample(self, n: int, seed: int = 0) -> Dataset:
        idx = random.Random(seed).sample(range(len(self)), min(n, len(self)))
        return self._derive(self._data.select(sorted(idx)), "sample")

    def add_column(self, name: str, values: list[Any]) -> Dataset:
        return self._derive(self._data.add_column(name, values))

    # ---- operations: thin delegates, all logic lives in the modules ----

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
