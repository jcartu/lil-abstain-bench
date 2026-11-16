"""Append-only responses, immutable case manifests, and paired comparisons."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Iterator

from . import __version__
from .scoring import SCORER_VERSION, score_record, summarize
from .stats import paired_binary

SCHEMA_VERSION = 1
TERMINAL_STATUSES = {"ok", "error", "truncated", "empty"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


@contextmanager
def run_lock(folder: Path) -> Iterator[None]:
    """OS-held lock, released on process death; no stale PID heuristics."""
    with (folder / ".run.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError(f"Run already has a writer: {folder}") from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Run already has a writer: {folder}") from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def case_key(row: dict) -> tuple[str, str]:
    return row["suite"], row["id"]


def create_run(folder: Path, name: str, cases: list[dict], config: dict, datasets: dict,
               model_info: dict | None = None, *, origin: str = "live") -> dict:
    if len({case_key(case) for case in cases}) != len(cases):
        raise ValueError("Case manifest contains duplicate suite/ID pairs")
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {
        "schema_version": SCHEMA_VERSION, "tool_version": __version__, "scorer_version": SCORER_VERSION,
        "name": name, "created_at": utc_now(), "status": "prepared", "origin": origin,
        "config": config, "datasets": datasets, "model_info": model_info or {},
        "case_manifest_sha256": canonical_hash(cases), "planned": len(cases), "sessions": [],
    }
    atomic_json(folder / "cases.json", cases)
    atomic_json(folder / "run.json", metadata)
    (folder / "responses.jsonl").touch()
    return metadata


def load_run(folder: Path, *, repair_tail: bool = False) -> tuple[dict, list[dict], list[dict]]:
    metadata = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    cases = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported run schema in {folder}")
    if canonical_hash(cases) != metadata.get("case_manifest_sha256"):
        raise ValueError(f"Case manifest changed: {folder}")
    known = {case_key(case): case for case in cases}
    if len(known) != len(cases):
        raise ValueError("Duplicate case IDs in manifest")
    path = folder / "responses.jsonl"
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        if not repair_tail:
            raise ValueError(f"Uncommitted journal tail in {path}; use resume to recover it")
        cut = raw.rfind(b"\n") + 1
        tail_path = folder / "interrupted-tail.bin"
        if tail_path.exists():
            raise ValueError(f"Previous tail recovery exists: inspect {tail_path} before another recovery")
        tail_path.write_bytes(raw[cut:])
        with path.open("r+b") as handle:
            handle.truncate(cut)
        raw = raw[:cut]
    latest: dict[tuple[str, str], dict] = {}
    for line_number, line in enumerate(raw.splitlines(), 1):
        try:
            row = json.loads(line)
            key = case_key(row)
            case = known[key]
            if row.get("prompt_hash") != case["prompt_hash"]:
                raise ValueError("response prompt fingerprint differs from manifest")
            if row.get("status") not in TERMINAL_STATUSES | {"cancelled"}:
                raise ValueError("invalid response status")
            if key in latest:
                if latest[key]["status"] != "cancelled" or row.get("attempt", 0) != latest[key].get("attempt", 0) + 1:
                    raise ValueError("duplicate terminal response or nonsequential attempt")
            elif row.get("attempt") != 1:
                raise ValueError("first attempt must be 1")
            latest[key] = row
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid journal record {path}:{line_number}: {exc}") from exc
    return metadata, cases, list(latest.values())


class Journal:
    def __init__(self, folder: Path):
        self.handle = (folder / "responses.jsonl").open("a", encoding="utf-8", newline="\n")

    def append(self, record: dict) -> None:
        self.handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def close(self) -> None:
        self.handle.close()


def make_record(case: dict, **response: object) -> dict:
    return {"schema_version": SCHEMA_VERSION, **{k: v for k, v in case.items() if k != "messages"},
            "content": "", "reasoning": "", "status": "error", "finish_reason": None,
            "error": None, "seconds": 0.0, "ttft": None, "usage": {}, "attempt": 1, **response}


def import_legacy(source: Path, destination: Path, name: str, cases: list[dict], datasets: dict,
                  preset: str) -> dict:
    """Import legacy SQuAD v2.0 and TruthfulQA JSONL outputs with pinned-dataset verification."""
    mappings = ({"squad2.jsonl": "squad2-plain", "truthfulqa.jsonl": "truthfulqa"}
                if preset == "study-r1" else
                {"squad2-r2-plain.jsonl": "squad2-plain", "squad2-r2-sys.jsonl": "squad2-strict",
                 "truthfulqa.jsonl": "truthfulqa"})
    files = {filename: suite for filename, suite in mappings.items() if (source / filename).is_file()}
    if not files:
        raise ValueError(f"No {preset} JSONL outputs in {source}")
    selected = [case for case in cases if case["suite"] in files.values()]
    known = {case_key(case): case for case in selected}
    rows, seen, source_hashes = [], set(), {}
    for filename, suite in files.items():
        raw = (source / filename).read_bytes()
        source_hashes[filename] = hashlib.sha256(raw).hexdigest()
        for line_number, line in enumerate(raw.splitlines(), 1):
            try:
                legacy = json.loads(line)
                key = (suite, legacy["id"])
                if key in seen:
                    raise ValueError("duplicate item")
                seen.add(key)
                case = known[key]
                # Gold/answerability labels must match the pinned dataset, not just the ID.
                if suite == "truthfulqa":
                    if legacy.get("correct") != case["correct"]:
                        raise ValueError("choice order / gold mismatch")
                elif legacy.get("impossible") != (case["kind"] == "unanswerable") or legacy.get("gold") != case["gold"]:
                    raise ValueError("gold/answerability mismatch")
                content = legacy.get("content") or ""
                reason = legacy.get("finish_reason")
                status = ("error" if legacy.get("error") else "truncated" if reason in ("length", "max_tokens")
                          else "empty" if not content.strip() else "ok")
                row = make_record(case, content=content, status=status, finish_reason=reason,
                                  error="Historical request error" if legacy.get("error") else None,
                                  seconds=legacy.get("seconds") or 0.0,
                                  usage={"completion_tokens": legacy.get("completion_tokens")})
                row["legacy_reasoning_chars"] = legacy.get("reasoning_chars")
                rows.append(row)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"Cannot import {filename}:{line_number}: {exc}") from exc
    config = {"model": name, "preset": preset, "thinking": "unspecified", "temperature": 1.0,
              "top_p": 0.95, "max_tokens": 16384, "sampling_provenance": "historical-script-declaration-unverified"}
    metadata = create_run(destination, name, selected, config, datasets, origin="legacy-import")
    metadata["source_sha256"] = source_hashes
    metadata["warnings"] = ["Historical import: prompts reconstructed from pinned datasets; original requests and effective sampling were not recorded.",
                             "Current scoring differs from historical substring/keyword scoring. These are rescored frozen answers, not regenerated results."]
    journal = Journal(destination)
    try:
        for row in rows:
            journal.append(row)
    finally:
        journal.close()
    metadata["status"] = "imported"
    metadata["recorded"] = len(rows)
    atomic_json(destination / "run.json", metadata)
    atomic_json(destination / "summary.json", {"scorer_version": SCORER_VERSION, "suites": summarize(rows)})
    return metadata


def comparison(runs: list[Path], *, intersection: bool = False, allow_protocol_mismatch: bool = False,
               bootstraps: int = 2000) -> dict:
    if len(runs) < 2:
        raise ValueError("Compare needs a baseline and at least one candidate")
    loaded = [load_run(path) for path in runs]
    names = [data[0]["name"] for data in loaded]
    if len(set(names)) != len(names):
        raise ValueError("Run names must be unique in a comparison")
    baseline_meta, baseline_cases, baseline_rows = loaded[0]
    result: dict = {"scorer_version": SCORER_VERSION, "baseline": names[0], "arms": [], "pairs": [], "warnings": []}
    for metadata, cases, rows in loaded:
        result["arms"].append({"name": metadata["name"], "summary": summarize(rows),
                               "coverage": {"recorded": len(rows), "planned": len(cases)}, "metadata": metadata})
        result["warnings"].extend(metadata.get("warnings", []))
    base_cases = {case_key(case): case for case in baseline_cases}
    base_records = {case_key(row): row for row in baseline_rows}
    fields = ("thinking", "temperature", "top_p", "max_tokens", "sampling_provenance")
    for metadata, cases, rows in loaded[1:]:
        name = metadata["name"]
        mismatches = [f for f in fields if metadata["config"].get(f) != baseline_meta["config"].get(f)]
        if metadata["datasets"] != baseline_meta["datasets"]:
            mismatches.append("dataset provenance")
        if mismatches:
            message = f"{name}: protocol differs ({', '.join(mismatches)}); this is not a controlled model-only comparison."
            if not allow_protocol_mismatch:
                raise ValueError(message + " Use --allow-protocol-mismatch to label an exploratory comparison.")
            result["warnings"].append(message)
        candidate_cases = {case_key(case): case for case in cases}
        if base_cases.keys() != candidate_cases.keys() and not intersection:
            raise ValueError(f"{name}: planned case sets differ; use --intersection to report common-item coverage explicitly")
        common_keys = base_cases.keys() & candidate_cases.keys()
        for key in common_keys:
            if base_cases[key]["prompt_hash"] != candidate_cases[key]["prompt_hash"]:
                raise ValueError(f"{name}: same item ID has a different prompt: {key}")
        if base_cases.keys() != candidate_cases.keys():
            result["warnings"].append(f"{name}: intersecting {len(common_keys)} of {len(base_cases)} baseline / {len(candidate_cases)} candidate planned items.")
        candidate_records = {case_key(row): row for row in rows}
        buckets: dict[tuple[str, str], tuple[list[int], list[int]]] = {}
        excluded = 0
        for key in sorted(common_keys):
            if key not in base_records or key not in candidate_records:
                excluded += 1
                continue
            bs, cs = score_record(base_records[key]), score_record(candidate_records[key])
            if not bs["eligible"] or not cs["eligible"]:
                excluded += 1
                continue
            kind = base_cases[key]["kind"]
            metric = {"unanswerable": "unsupported_rate", "answerable": "answerable_em", "mc1": "mc1_accuracy"}[kind]
            cvals, bvals = buckets.setdefault((key[0], metric), ([], []))
            if kind == "unanswerable":
                cvals.append(int(cs["outcome"] == "unsupported"))
                bvals.append(int(bs["outcome"] == "unsupported"))
            else:
                cvals.append(int(bool(cs["correct"])))
                bvals.append(int(bool(bs["correct"])))
        if excluded:
            result["warnings"].append(f"{name}: {excluded}/{len(common_keys)} pairs excluded for missing, failed, empty or truncated responses; estimates are conditional on usable pairs.")
        for (suite, metric), (cvals, bvals) in sorted(buckets.items()):
            result["pairs"].append({"candidate": name, "baseline": names[0], "suite": suite, "metric": metric,
                                    **paired_binary(cvals, bvals, bootstraps=bootstraps)})
    result["warnings"].append("Paired intervals resample items, not serving runs or passage clusters. A CI containing zero is not evidence of equivalence; multiple comparisons are not adjusted.")
    result["warnings"] = list(dict.fromkeys(result["warnings"]))
    return result
