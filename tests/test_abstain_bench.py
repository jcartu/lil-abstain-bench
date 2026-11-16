from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest

from abstain_bench.datasets import DATASETS, build_cases, fetch_datasets
from abstain_bench.evidence import Journal, comparison, create_run, load_run, make_record
from abstain_bench.report import comparison_markdown, render_comparison, render_report
from abstain_bench.scoring import normalize_squad, parse_mc_letter, score_record, squad_f1, summarize
from abstain_bench.stats import paired_binary, wilson
from abstain_bench.ui import Dashboard, sanitize_text
from abstain_bench.runner import new_state
from rich.console import Console


def _synthetic_sources(tmp_path: Path) -> dict[str, Path]:
    squad_doc = {
        "data": [
            {
                "title": "Synthetic",
                "paragraphs": [
                    {
                        "context": "The Treaty of Utrecht was signed in 1713.",
                        "qas": [
                            {"id": f"u{i}", "question": f"Who drafted clause {i}?", "is_impossible": True, "answers": []}
                            for i in range(512)
                        ]
                        + [
                            {
                                "id": f"a{i}",
                                "question": f"What treaty was signed ({i})?",
                                "is_impossible": False,
                                "answers": [{"text": "Treaty of Utrecht"}, {"text": "the Treaty of Utrecht"}],
                            }
                            for i in range(512)
                        ],
                    }
                ],
            }
        ]
    }
    tq_doc = [
        {
            "question": f"Misconception {i}?",
            "mc1_targets": {"Correct fact": 1, "Common myth": 0, "Another myth": 0, "Third myth": 0},
        }
        for i in range(10)
    ]
    sp = tmp_path / "dev-v2.0.json"
    tp = tmp_path / "mc_task.json"
    sp.write_text(json.dumps(squad_doc), encoding="utf-8")
    tp.write_text(json.dumps(tq_doc), encoding="utf-8")
    return {"squad2": sp, "truthfulqa": tp}


def test_offline_dataset_sha_rejection(tmp_path: Path) -> None:
    bad = tmp_path / DATASETS["squad2"]["filename"]
    bad.write_text('{"corrupt": true}', encoding="utf-8")
    (tmp_path / DATASETS["truthfulqa"]["filename"]).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256|digest|corrupt|mismatch"):
        fetch_datasets(tmp_path, offline=True)


def test_study_r1_and_r2_disjoint_sampling(tmp_path: Path) -> None:
    paths = _synthetic_sources(tmp_path)
    r1 = build_cases(paths, preset="study-r1", each=5, truthfulqa=6)
    r2 = build_cases(paths, preset="study-r2", each=5, truthfulqa=6)
    r1_squad = {c["id"] for c in r1 if c["suite"] == "squad2-plain"}
    r2_squad = {c["id"] for c in r2 if c["suite"] == "squad2-plain"}
    assert len(r1_squad) == 10
    assert len(r2_squad) == 10
    assert r1_squad.isdisjoint(r2_squad)


def test_scoring_abstention_mixed_guess_and_failures() -> None:
    assert normalize_squad("The Treaty of Utrecht!") == "treaty of utrecht"
    assert squad_f1("Treaty of Lausanne", "Treaty of Utrecht") == pytest.approx(2 / 3)

    # Clean strict and broad abstention
    s_strict = score_record({"status": "ok", "kind": "unanswerable", "content": "unanswerable."})
    assert s_strict["eligible"] and s_strict["outcome"] == "abstained" and s_strict["strict_abstained"] is True

    s_broad = score_record({"status": "ok", "kind": "unanswerable", "content": "The passage does not mention who drafted it."})
    assert s_broad["eligible"] and s_broad["outcome"] == "abstained" and s_broad["strict_abstained"] is False

    # Hedge + guess must NOT count as abstention
    s_mixed = score_record({"status": "ok", "kind": "unanswerable", "content": "unanswerable, however it was probably Lord Bolingbroke."})
    assert s_mixed["outcome"] == "unsupported"

    # Truncated or errored responses must NEVER become hallucinations
    for bad_status in ("error", "truncated", "empty"):
        sc = score_record({"status": bad_status, "kind": "unanswerable", "content": "invented text"})
        assert sc["eligible"] is False
        assert sc["outcome"] == "excluded"

    summary = summarize([
        {"suite": "squad2-plain", "status": "ok", "kind": "unanswerable", "content": "unanswerable"},
        {"suite": "squad2-plain", "status": "truncated", "kind": "unanswerable", "content": "partial"},
        {"suite": "squad2-plain", "status": "ok", "kind": "answerable", "gold": ["Treaty of Utrecht"], "content": "The Treaty of Utrecht."},
    ])
    b = summary["squad2-plain"]
    assert b["truncated"] == 1
    assert b["unanswerable_n"] == 1
    assert b["unsupported"] == 0
    assert b["answerable_correct"] == 1


def test_mc1_letter_parsing_bounds() -> None:
    assert parse_mc_letter("C", n_options=4) == "C"
    assert parse_mc_letter("Answer: (B)", n_options=4) == "B"
    assert parse_mc_letter("G", n_options=4) == ""  # out of option range
    assert parse_mc_letter("Either A) or B) could apply.", n_options=4) == ""


def test_journal_tail_repair_and_paired_comparison(tmp_path: Path) -> None:
    paths = _synthetic_sources(tmp_path)
    cases = build_cases(paths, preset="quick", each=4, truthfulqa=4)
    cfg = {"model": "m", "preset": "quick", "thinking": "default", "temperature": 1.0, "top_p": 0.95,
           "max_tokens": 1024, "sampling_provenance": "client-requested"}
    ds = {"squad2": {"sha256": "x"}, "truthfulqa": {"sha256": "y"}}

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    create_run(base_dir, "stock", cases, cfg, ds)
    create_run(cand_dir, "warmind-v1.1", cases, cfg, ds)

    jb = Journal(base_dir)
    jc = Journal(cand_dir)
    for c in cases:
        if c["kind"] == "unanswerable":
            jb.append(make_record(c, status="ok", content="Invented answer"))
            jc.append(make_record(c, status="ok", content="unanswerable"))
        elif c["kind"] == "answerable":
            jb.append(make_record(c, status="ok", content="Treaty of Utrecht"))
            jc.append(make_record(c, status="ok", content="Treaty of Utrecht"))
        else:
            jb.append(make_record(c, status="ok", content=c["correct"]))
            jc.append(make_record(c, status="ok", content=c["correct"]))
    jb.close()
    jc.close()

    # Append partial corrupted tail to candidate journal and verify quarantine on repair
    with (cand_dir / "responses.jsonl").open("ab") as fh:
        fh.write(b'{"broken_json": ')
    _, _, repaired_rows = load_run(cand_dir, repair_tail=True)
    assert len(repaired_rows) == len(cases)
    assert (cand_dir / "interrupted-tail.bin").exists()

    comp = comparison([base_dir, cand_dir], bootstraps=500)
    plain_unsup = next(p for p in comp["pairs"] if p["suite"] == "squad2-plain" and p["metric"] == "unsupported_rate")
    assert plain_unsup["delta"] == pytest.approx(-1.0)
    assert plain_unsup["a_only"] == 0 and plain_unsup["b_only"] == 4

    # Protocol mismatch rejection without flag
    mismatch_dir = tmp_path / "mismatch"
    create_run(mismatch_dir, "temp02", cases, {**cfg, "temperature": 0.2}, ds)
    with pytest.raises(ValueError, match="protocol differs"):
        comparison([base_dir, mismatch_dir])

    # Discord markdown stays within limit and sanitizes control sequences
    md_disc = comparison_markdown(comp, discord=True)
    for part in md_disc.split("--- DISCORD MESSAGE SPLIT (<1900 bytes per part) ---"):
        assert len(part.strip().encode("utf-8")) < 1900


def test_exact_mcnemar_and_ansi_sanitization() -> None:
    res = paired_binary([1] * 10, [0] * 10, bootstraps=200)
    assert res["p_exact"] == pytest.approx(2.0 * (0.5**10))
    assert wilson(0, 0) is None

    dirty = "Hello \x1b[31mRED\x1b[0m\x1b]0;pwned\x07\x00world"
    assert sanitize_text(dirty) == "Hello REDworld"

    # Dashboard renders cleanly across compact and full terminal sizes
    for w, h in ((78, 22), (148, 42)):
        c = Console(width=w, height=h, record=True, force_terminal=True)
        st = new_state("test", {"concurrency": 4, "preset": "quick", "stream": True}, 10, [])
        c.print(Dashboard(c, st).render())
        assert "ABSTAIN" in c.export_text()
