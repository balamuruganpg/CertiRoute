"""Round 54 fixes: the live-study ledger files reject repeated JSON keys.

The budget journal, the resume checkpoint (``responses.jsonl``, ``splits.json``,
``results.json``) and the pilot report that gates the full study were parsed with
``json.loads``, which keeps the last of two repeated keys. A settle line with
``"usd": 0.40, "usd": 0.10`` charged $0.10, a saved ``"phase": "test", "phase":
"acquisition"`` row was reused as acquisition, and ``"eligible_for_full_study":
false, "eligible_for_full_study": true`` started the paid full study. The
checkpoint also treated any truthy ``ok`` / ``cost_known`` (even ``"false"``) and a
float ``200.0`` status as a reusable success.
"""

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from certiroute.provenance import content_hash
from eval import live_study
from eval.live import Budget, DuplicateKeyError, unique_object
from eval.live_recovery import ResumeError, load_checkpoint

RESERVE = b'{"event":"reserve","id":"a1","usd":0.50}\n'


def _open(tmp_path: Path, raw: bytes) -> tuple[Path, Budget]:
    path = tmp_path / "budget.jsonl"
    path.write_bytes(raw)
    return path, Budget(path, 2.5)


# --- budget journal (r4#7) ---------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        # Settle: the last usd is lower (was charged $0.10) or higher.
        RESERVE + b'{"event":"settle","id":"a1","usd":0.40,"usd":0.10}\n',
        RESERVE + b'{"event":"settle","id":"a1","usd":0.10,"usd":0.40}\n',
        # Reserve: the last usd is lower, so an honest $0.40 settle halted the budget.
        b'{"event":"reserve","id":"a1","usd":0.50,"usd":0.10}\n'
        b'{"event":"settle","id":"a1","usd":0.40}\n',
        # A repeated id moved the settlement onto another reservation.
        RESERVE + b'{"event":"settle","id":"zz","id":"a1","usd":0.10}\n',
        # A repeated event kind.
        RESERVE + b'{"event":"settle","event":"reserve","id":"a1","usd":0.10}\n',
        # A repeated recovery marker.
        RESERVE + b'{"event":"settle","id":"a1","usd":0.50,"recovered":"unsettled_reservation"}\n'
        b'{"event":"settle","id":"a1","usd":0.10,"recovered":"x",'
        b'"recovered":"unsettled_reservation"}\n',
        # A repeat inside nested metadata.
        RESERVE + b'{"event":"settle","id":"a1","usd":0.40,"usage":{"cost":1,"cost":0}}\n',
        # A complete final line without a newline is not a torn append.
        RESERVE + b'{"event":"settle","id":"a1","usd":0.40,"usd":0.10}',
        # With a UTF-8 BOM, and after CRLF rows.
        RESERVE.replace(b"\n", b"\r\n") + b'\xef\xbb\xbf{"event":"settle","id":"a1","usd":0.40,'
        b'"usd":0.10}\r\n',
    ],
)
def test_journal_repeated_key_fails_closed_and_keeps_the_file(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "budget.jsonl"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="repeats an object key"):
        Budget(path, 2.5)
    assert path.read_bytes() == raw
    assert not (tmp_path / "budget.jsonl.quarantine").exists()


def test_journal_repeated_key_after_blank_lines_before_an_unterminated_tail(
    tmp_path: Path,
) -> None:
    raw = RESERVE + b"\n\n" + b'{"event":"settle","id":"a1","usd":0.40,"usd":0.10}'
    path = tmp_path / "budget.jsonl"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="repeat"):
        Budget(path, 2.5)
    assert path.read_bytes() == raw


def test_journal_controls_still_replay(tmp_path: Path) -> None:
    _, honest = _open(tmp_path, RESERVE + b'{"event":"settle","id":"a1","usd":0.40}\n')
    assert honest.charged == pytest.approx(0.40)
    assert honest.halted is False

    # Keys that differ only in case are different keys.
    usage = b'"usage":{"Cost":1,"cost":2,"nested":{"a":1}}'
    other = tmp_path / "other"
    other.mkdir()
    _, cased = _open(other, RESERVE + b'{"event":"settle","id":"a1","usd":0.40,' + usage + b"}\n")
    assert cased.charged == pytest.approx(0.40)

    # A torn final append is still quarantined; the hold stays charged.
    torn_dir = tmp_path / "torn"
    torn_dir.mkdir()
    path, torn = _open(torn_dir, RESERVE + b'{"event":"settle","id":"a1","us')
    assert torn.charged == pytest.approx(0.50)
    assert (torn_dir / "budget.jsonl.quarantine").exists()
    assert path.read_bytes().startswith(RESERVE)

    # The skip rule for an invalid amount is unchanged.
    skip_dir = tmp_path / "skip"
    skip_dir.mkdir()
    _, skipped = _open(skip_dir, b'{"event":"reserve","id":"x","usd":"0.02"}\n')
    assert skipped.charged == 0


def test_budget_written_journal_reopens(tmp_path: Path) -> None:
    path = tmp_path / "budget.jsonl"
    budget = Budget(path, 2.5)
    metadata = {"tier": "cheap", "usage": {"prompt_tokens": 3, "Cost": 1, "cost": 2}}
    budget.settle(budget.reserve(0.5, metadata), 0.25, {**metadata, "usd": 9, "id": "x"})
    budget.reserve(0.125, {"event": "ignored", "id": "ignored"})
    reopened = Budget(path, 2.5)
    assert reopened.charged == pytest.approx(0.375)
    assert reopened.halted is False


def test_unique_object_hook() -> None:
    assert json.loads('{"a":1,"b":{"a":2}}', object_pairs_hook=unique_object) == {
        "a": 1,
        "b": {"a": 2},
    }
    with pytest.raises(DuplicateKeyError):
        json.loads('{"a":1,"a":1}', object_pairs_hook=unique_object)
    # Not a JSONDecodeError, so the journal never mistakes it for a torn append.
    assert not issubclass(DuplicateKeyError, json.JSONDecodeError)
    assert issubclass(DuplicateKeyError, ValueError)


# --- resume checkpoint (r2#2) ------------------------------------------------

SPLITS = {
    "mode": "full",
    "train": ["a"],
    "calibration": ["b"],
    "test": ["c"],
    "source_sha256": "source",
    "spec": {"model": "fixed"},
}


def _checkpoint(tmp_path: Path) -> tuple[Budget, str]:
    budget = Budget(tmp_path / "journal", 1)
    ident = budget.reserve(0.01, {})
    budget.settle(ident, 0.001, {})
    (tmp_path / "splits.json").write_text(json.dumps(SPLITS))
    (tmp_path / "results.json").write_text(json.dumps({"status": "incomplete"}))
    return budget, ident


def _item(ident: str, **changes: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": "a",
        "policy": "cheap-only",
        "phase": "acquisition",
        "status": 200,
        "ok": True,
        "cost_known": True,
        "output": "7",
        "cost_usd": 0.001,
        "attempts": [{"id": ident, "tier": "cheap", "cost_usd": 0.001}],
    }
    item.update(changes)
    return item


def _with_repeat(item: dict[str, Any], key: str, first: object) -> str:
    """The item's JSON with ``key`` written twice: ``first``, then its value.

    Only the first occurrence is repeated; every key used here is top-level there.
    """
    text = json.dumps(item)
    marker = f'"{key}": '
    repeated = text.replace(marker, marker + json.dumps(first) + ", " + marker, 1)
    assert json.loads(repeated)[key] == item[key]
    return repeated


@pytest.mark.parametrize(
    "key,first",
    [
        ("ok", False),
        ("status", 500),
        ("output", "WRONG"),
        ("cost_known", False),
        # Test data must never be reused as acquisition.
        ("phase", "test"),
        ("policy", "strong-only"),
        ("id", "c"),
    ],
)
def test_checkpoint_line_with_repeated_key_is_rejected(
    tmp_path: Path, key: str, first: object
) -> None:
    budget, ident = _checkpoint(tmp_path)
    (tmp_path / "responses.jsonl").write_text(_with_repeat(_item(ident), key, first) + "\n")
    with pytest.raises(ResumeError, match="malformed") as caught:
        load_checkpoint(tmp_path, SPLITS, budget)
    assert isinstance(caught.value.__cause__, DuplicateKeyError)


def test_checkpoint_repeated_key_inside_an_attempt_is_rejected(tmp_path: Path) -> None:
    budget, ident = _checkpoint(tmp_path)
    line = json.dumps(_item(ident)).replace('"tier": "cheap"', '"tier": "strong", "tier": "cheap"')
    (tmp_path / "responses.jsonl").write_text(line + "\n")
    with pytest.raises(ResumeError, match="malformed"):
        load_checkpoint(tmp_path, SPLITS, budget)


def test_checkpoint_splits_and_results_with_repeated_key_are_rejected(tmp_path: Path) -> None:
    budget, ident = _checkpoint(tmp_path)
    (tmp_path / "responses.jsonl").write_text(json.dumps(_item(ident)) + "\n")
    load_checkpoint(tmp_path, SPLITS, budget)

    splits = json.dumps(SPLITS).replace('"mode": "full"', '"mode": "pilot", "mode": "full"')
    (tmp_path / "splits.json").write_text(splits)
    with pytest.raises(ResumeError, match="malformed"):
        load_checkpoint(tmp_path, SPLITS, budget)

    (tmp_path / "splits.json").write_text(json.dumps(SPLITS))
    (tmp_path / "results.json").write_text('{"status": "complete", "status": "incomplete"}')
    with pytest.raises(ResumeError, match="malformed"):
        load_checkpoint(tmp_path, SPLITS, budget)


@pytest.mark.parametrize(
    "changes",
    [
        {"ok": 1},
        {"ok": "true"},
        # A truthy string was reused as a success.
        {"ok": "false"},
        {"ok": 1.0},
        {"ok": None},
        {"cost_known": 1},
        {"cost_known": "yes"},
        # Failed rows need booleans too.
        {"ok": 0, "status": 500},
        {"ok": False, "cost_known": 0, "status": 500},
    ],
)
def test_checkpoint_requires_json_booleans(tmp_path: Path, changes: dict[str, Any]) -> None:
    budget, ident = _checkpoint(tmp_path)
    (tmp_path / "responses.jsonl").write_text(json.dumps(_item(ident, **changes)) + "\n")
    with pytest.raises(ResumeError, match="Invalid saved acquisition response"):
        load_checkpoint(tmp_path, SPLITS, budget)


@pytest.mark.parametrize("status", [200.0, "200", True, None, 201])
def test_checkpoint_success_requires_integer_200(tmp_path: Path, status: object) -> None:
    budget, ident = _checkpoint(tmp_path)
    (tmp_path / "responses.jsonl").write_text(json.dumps(_item(ident, status=status)) + "\n")
    with pytest.raises(ResumeError, match="successful acquisition status"):
        load_checkpoint(tmp_path, SPLITS, budget)


def test_checkpoint_controls_still_load(tmp_path: Path) -> None:
    budget = Budget(tmp_path / "journal", 1)
    failed = budget.reserve(0.01, {})
    budget.settle(failed, 0.002, {})
    ident = budget.reserve(0.01, {})
    budget.settle(ident, 0.001, {})
    (tmp_path / "splits.json").write_text(json.dumps(SPLITS))
    (tmp_path / "results.json").write_text(json.dumps({"status": "incomplete"}))
    rows = [
        _item(
            failed,
            ok=False,
            status=500,
            output="",
            cost_usd=0.002,
            attempts=[{"id": failed, "tier": "cheap", "cost_usd": 0.002}],
        ),
        _item(ident, attempts=[{"id": ident, "tier": "cheap", "cost_usd": 0.001, "usage": None}]),
    ]
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (tmp_path / "responses.jsonl").write_text(text)
    loaded = load_checkpoint(tmp_path, SPLITS, budget)
    assert [row["ok"] for row in loaded] == [False, True]
    assert loaded[1]["status"] == 200


# --- pilot report gate (new) -------------------------------------------------


def _pilot_setup(tmp_path: Path) -> tuple[dict[str, Any], Path, Path, dict[str, Any]]:
    spec = json.loads(Path("configs/live.study.json").read_bytes())
    spec["pricing_as_of"] = date.today().isoformat()
    config = tmp_path / "live.json"
    config.write_text(json.dumps(spec))
    journal = tmp_path / "budget.jsonl"
    budget = Budget(journal, spec["budget_usd"])
    budget.settle(budget.reserve(0.01, {}), 0.01, {})
    half = spec["pilot_requests"] // 2
    report = {
        "status": "pilot_complete",
        "spec_sha256": content_hash(spec),
        "request_count": spec["pilot_requests"],
        "eligible_for_full_study": True,
        "summaries": {
            policy: {"requests": half, "error_rate": 0, "unknown_cost_requests": 0}
            for policy in ("cheap-only", "strong-only")
        },
        "projected_full_study_usd": 0.5,
        "budget_charged_usd_including_prior_runs": 0.01,
        "journal": str(journal.resolve()),
    }
    return spec, config, journal, report


def _run_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pilot_text: str
) -> tuple[SystemExit, list[int]]:
    _, config, journal, _ = _pilot_setup(tmp_path)
    pilot = tmp_path / "pilot.json"
    pilot.write_text(pilot_text)
    called: list[int] = []

    async def fake_study(*args: object, **kwargs: object) -> dict[str, Any]:
        called.append(1)
        raise ValueError("stopped before any provider call")

    monkeypatch.setattr(live_study, "study", fake_study)
    argv = ["live_study", "--config", str(config), "--execute", "--mode", "full"]
    argv += ["--confirm-account-pricing", "--pilot-report", str(pilot)]
    argv += ["--out", str(tmp_path / "out"), "--journal", str(journal)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as caught:
        live_study.main()
    assert not journal.with_suffix(".lock").exists()
    return caught.value, called


def test_full_study_rejects_pilot_report_with_repeated_eligibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _, _, _, report = _pilot_setup(tmp_path)
    text = _with_repeat(report, "eligible_for_full_study", False)
    # A first-key reader sees the pilot as ineligible.
    first = json.loads(text, object_pairs_hook=lambda pairs: dict(reversed(pairs)))
    assert first["eligible_for_full_study"] is False
    stopped, called = _run_full(tmp_path, monkeypatch, text)
    assert stopped.code == 2
    assert called == []
    assert "Invalid pilot report: Duplicate object key" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "key,first",
    [("status", "pilot_failed"), ("journal", "/elsewhere"), ("projected_full_study_usd", 9.0)],
)
def test_load_pilot_report_rejects_any_repeated_key(
    tmp_path: Path, key: str, first: object
) -> None:
    _, _, _, report = _pilot_setup(tmp_path)
    path = tmp_path / "pilot.json"
    path.write_text(_with_repeat(report, key, first))
    with pytest.raises(DuplicateKeyError):
        live_study.load_pilot_report(path)
    nested = json.dumps(report).replace('"error_rate": 0', '"error_rate": 0.5, "error_rate": 0', 1)
    path.write_text(nested)
    with pytest.raises(DuplicateKeyError):
        live_study.load_pilot_report(path)


def test_pilot_report_must_be_an_object_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "list.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        live_study.load_pilot_report(path)
    stopped, called = _run_full(tmp_path, monkeypatch, "{")
    assert stopped.code == 2
    assert called == []
    assert "Invalid pilot report" in capsys.readouterr().err


def test_honest_pilot_report_still_reaches_the_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec, _, journal, report = _pilot_setup(tmp_path)
    path = tmp_path / "honest.json"
    path.write_text(json.dumps(report))
    loaded = live_study.load_pilot_report(path)
    assert loaded == report
    live_study.validate_pilot_report(loaded, spec, Budget(journal, spec["budget_usd"]))
    stopped, called = _run_full(tmp_path, monkeypatch, json.dumps(report))
    assert called == [1]
    assert stopped.code != 2
