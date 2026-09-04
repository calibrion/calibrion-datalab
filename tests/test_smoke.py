"""End-to-end smoke test: quality -> repair -> adapt on a small SFT dataset."""

import json

import pytest

from calibrion import Dataset, Report, Severity, load
from calibrion.quality import all_checks
from calibrion.repair import all_fixes


def make_rows():
    good = [
        {"prompt": f"How do I reset my password on the banking app? (variant {i})",
         "response": "Open Settings, choose Security, then tap Reset password and follow the emailed link."}
        for i in range(30)
    ]
    return good + [
        {"prompt": "Duplicate question", "response": "Duplicate answer."},
        {"prompt": "Duplicate question", "response": "Duplicate answer."},          # exact_duplicate
        {"prompt": "What is the capital of France?", "response": ""},               # empty_field
        {"prompt": "Echo this", "response": "Echo this"},                           # prompt_equals_response
        {"prompt": "Tell me about photosynthesis in detail",
         "response": "Photosynthesis converts light into chemical energy, and the process begins when chlorophyll absorbs"},  # truncated
        {"prompt": "Write a poem", "response": "Roses are red. " * 400},              # length_outlier
    ]


@pytest.fixture
def ds():
    return Dataset.from_list(make_rows(), name="bank-support")


def test_schema_detection(ds):
    assert ds.schema.kind == "sft"
    assert ds.schema.prompt == "prompt" and ds.schema.response == "response"
    assert Dataset.from_list([{"chosen": "a", "rejected": "b"}]).schema.kind == "preference"
    assert Dataset.from_list([{"messages": [{"role": "user", "content": "hi"}]}]).schema.kind == "chat"
    assert Dataset.from_list([{"text": "hello"}]).schema.kind == "text"


def test_quality_finds_planted_defects(ds):
    report = ds.quality()
    by_check = report.by_check()
    assert len(by_check["exact_duplicate"]) == 1
    assert len(by_check["empty_field"]) == 1
    assert len(by_check["prompt_equals_response"]) == 1
    assert len(by_check["truncated_response"]) == 1
    assert len(by_check["length_outlier"]) >= 1
    jury = next(s for s in report.summaries if s.check == "jury")
    assert jury.skipped and "LLM" in jury.skipped
    assert report.n_flagged_rows >= 4


def test_report_roundtrip(ds, tmp_path):
    report = ds.quality()
    path = report.save(tmp_path / "r.json")
    loaded = Report.load(path)
    assert loaded.to_dict() == report.to_dict()
    md = report.to_markdown()
    assert "exact_duplicate" in md and "| check |" in md


def test_repair_drops_errors_only(ds):
    report = ds.quality()
    fixed, log = ds.repair(report)
    errors = report.flagged_ids(Severity.ERROR)
    assert len(fixed) == len(ds) - len(errors)
    assert log.n_dropped == len(errors)
    assert not (set(fixed.ids()) & errors)
    assert all(c.action == "drop" for c in log.changes)
    # Repair is non-destructive: the original is untouched.
    assert len(ds) == len(make_rows())
    json.loads(log.to_json())


def test_adapt_keyword(ds):
    subset = ds.adapt(query="reset password banking app", k=5)
    assert len(subset) == 5
    assert all("password" in r["prompt"] for r in subset)
    thresh = ds.adapt(query="photosynthesis chlorophyll", threshold=0.5)
    assert 1 <= len(thresh) <= 2
    with pytest.raises(ValueError):
        ds.adapt(query="x", k=1, threshold=0.5)


def test_jsonl_roundtrip_and_load(ds, tmp_path):
    p = ds.to_jsonl(tmp_path / "d.jsonl")
    again = load(str(p))
    assert len(again) == len(ds)
    assert "_id" not in again.rows[0] or again.rows[0]["_id"]  # ids regenerated, not leaked


def test_registries_list_builtins():
    assert {"empty_field", "exact_duplicate", "jury"} <= set(all_checks())
    assert {"dedupe", "drop_flagged"} <= set(all_fixes())


def test_cloud_backend_not_available(ds):
    with pytest.raises(ValueError, match="cloud backend is not available"):
        ds.quality(backend="cloud")


def test_ids_stable_across_loads(tmp_path):
    rows = make_rows()
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    a, b = load(str(p)), load(str(p))
    assert a.ids() == b.ids()
    assert len(set(a.ids())) == len(rows)          # duplicates still get distinct ids
    report = a.quality()
    _fixed, log = b.repair(report)                 # report from one load applies to another
    assert log.n_dropped == len(report.flagged_ids(Severity.ERROR)) > 0
