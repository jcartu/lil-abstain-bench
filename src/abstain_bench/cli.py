"""Command-line interface for ABSTAIN (lil-abstain-bench)."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import sys
import time

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from . import __version__
from .datasets import DATASETS, build_cases, fetch_datasets
from .evidence import atomic_json, comparison, import_legacy, load_run
from .report import comparison_markdown, render_comparison, render_report
from .runner import Keys, execute, new_state, normalize_base
from .scoring import SCORER_VERSION, summarize
from .ui import ACCENT_RED, FRAME_BORDER, PANEL_BOX, PHOSPHOR, REPORT_MUTED, Dashboard, sanitize_text

DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "lil-abstain-bench" / "datasets"


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-")
    return slug or "run"


def _save_svg_renderable(renderable, path: Path, title: str, width: int = 148) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(os.devnull, "w") as devnull:
        rec = Console(record=True, width=width, force_terminal=True, color_system="truecolor", file=devnull)
        rec.print(renderable)
        rec.save_svg(str(path), title=title)


def _dataset_provenance() -> dict:
    return {k: {"filename": v["filename"], "sha256": v["sha256"], "license": v["license"]} for k, v in DATASETS.items()}


def _cmd_fetch(args: argparse.Namespace, console: Console) -> int:
    with console.status(f"[bold {PHOSPHOR}]Verifying SHA-256 pinned datasets in {args.data_dir}...[/]", spinner="dots"):
        paths = fetch_datasets(args.data_dir, offline=args.offline)
    lines = [f"{k:<12}  {p}  ({DATASETS[k]['sha256'][:16]}...)" for k, p in sorted(paths.items())]
    console.print(Panel("\n".join(lines), title=f"[bold {PHOSPHOR}] Pinned Datasets Ready [/]",
                        border_style=FRAME_BORDER, box=PANEL_BOX))
    return 0


def _cmd_run(args: argparse.Namespace, console: Console) -> int:
    base_url = normalize_base(args.base_url)
    suites = tuple(s.strip() for s in args.suites.split(",") if s.strip()) if args.suites else None
    with console.status(f"[bold {PHOSPHOR}]Verifying SHA-256 pinned datasets...[/]", spinner="dots"):
        paths = fetch_datasets(args.data_dir, offline=args.offline)
        cases = build_cases(paths, preset=args.preset, seed=args.seed, each=args.each,
                            truthfulqa=args.truthfulqa, suites=suites)
    if not cases:
        raise ValueError("Selected suite/count configuration produced 0 cases")

    out_dir = args.out or (Path("runs") / f"{_slugify(args.name or args.model or args.preset)}-{time.strftime('%Y%m%d-%H%M%S')}")
    config = {
        "base_url": base_url,
        "model": args.model,
        "preset": args.preset,
        "seed": args.seed,
        "each": args.each,
        "truthfulqa": args.truthfulqa,
        "suites": list(suites) if suites else ["squad2-plain", "squad2-strict", "truthfulqa"],
        "concurrency": args.concurrency,
        "thinking": args.thinking,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "stream": not args.no_stream,
        "sampling_provenance": "client-requested",
    }
    metadata, records = asyncio.run(
        execute(out_dir, config, cases, _dataset_provenance(), args.name, console,
                resume=False, plain=args.plain, api_key_env=args.api_key_env, export_svg=args.export_svg)
    )
    console.print(render_report(metadata["name"], records, metadata))
    console.print(f"[{REPORT_MUTED}]Saved run artifacts -> {out_dir}[/]")
    return 130 if metadata.get("status") == "interrupted" else 0


def _cmd_resume(args: argparse.Namespace, console: Console) -> int:
    metadata, _, _ = load_run(args.run_dir, repair_tail=False)
    config = dict(metadata["config"])
    if args.base_url:
        config["base_url"] = normalize_base(args.base_url)
    if args.concurrency:
        config["concurrency"] = args.concurrency
    if args.timeout:
        config["timeout"] = args.timeout
    metadata, records = asyncio.run(
        execute(args.run_dir, config, None, None, None, console,
                resume=True, plain=args.plain, api_key_env=args.api_key_env, export_svg=args.export_svg)
    )
    console.print(render_report(metadata["name"], records, metadata))
    return 130 if metadata.get("status") == "interrupted" else 0


def _cmd_report(args: argparse.Namespace, console: Console) -> int:
    metadata, _, records = load_run(args.run_dir)
    rep = render_report(metadata["name"], records, metadata)
    console.print(rep)
    if args.json:
        atomic_json(args.json, {"metadata": metadata, "scorer_version": SCORER_VERSION, "suites": summarize(records)})
    if args.export_svg:
        _save_svg_renderable(rep, args.export_svg, f"ABSTAIN · {metadata['name']}")
    return 0


def _cmd_compare(args: argparse.Namespace, console: Console) -> int:
    comp = comparison(args.runs, intersection=args.intersection,
                      allow_protocol_mismatch=args.allow_protocol_mismatch, bootstraps=args.bootstraps)
    rendered = render_comparison(comp)
    console.print(rendered)
    if args.discord:
        console.print()
        console.print(Panel(Text(comparison_markdown(comp, discord=True).rstrip()),
                            title=f"[bold {PHOSPHOR}] LiL Discord Paste Block [/]",
                            border_style=FRAME_BORDER, box=PANEL_BOX))
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(comparison_markdown(comp, discord=False), encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.json, comp)
    if args.export_svg:
        _save_svg_renderable(rendered, args.export_svg, f"ABSTAIN Comparison · vs {comp['baseline']}")
    return 0


def _cmd_import_legacy(args: argparse.Namespace, console: Console) -> int:
    with console.status(f"[bold {PHOSPHOR}]Loading pinned datasets for legacy verification...[/]", spinner="dots"):
        paths = fetch_datasets(args.data_dir, offline=args.offline)
        cases = build_cases(paths, preset=args.preset)
    name = args.name or args.source.name
    meta = import_legacy(args.source, args.dest, name, cases, _dataset_provenance(), preset=args.preset)
    _, _, records = load_run(args.dest)
    console.print(render_report(meta["name"], records, meta))
    console.print(f"[{REPORT_MUTED}]Imported {len(records)} verified records -> {args.dest}[/]")
    return 0


def _cmd_replay(args: argparse.Namespace, console: Console) -> int:
    metadata, cases, records = load_run(args.run_dir)
    subset = records[: args.limit] if args.limit else records
    slots = min(max(1, args.slots), max(1, len(subset)))
    state = new_state(metadata["name"], {**metadata.get("config", {}), "concurrency": slots}, len(cases), [], mode="REPLAY")
    state["warnings"] = list(metadata.get("warnings") or [])
    state["workers"] = [{"slot": i, "status": "idle", "content": "", "reasoning": ""} for i in range(slots)]
    dashboard = Dashboard(console, state)
    interactive = console.is_terminal and not args.plain
    step_delay = max(0.005, 0.20 / max(0.1, args.speed))

    with Keys(interactive) as keys:
        live = Live(dashboard.render(), console=console, refresh_per_second=12, auto_refresh=False,
                    screen=interactive, transient=False) if interactive else None
        try:
            if live:
                live.start()
            for idx, rec in enumerate(subset):
                k = keys.read()
                if k == "q":
                    state["status"] = "interrupted"
                    break
                if k:
                    dashboard.handle_key(k)
                wk = state["workers"][idx % slots]
                wk.update({
                    "status": "streaming",
                    "suite": rec["suite"],
                    "id": rec["id"],
                    "reasoning": (rec.get("reasoning") or "")[-1600:],
                    "content": (rec.get("content") or "")[-1600:],
                    "ttft": rec.get("ttft"),
                })
                state["records"].append(rec)
                state["completed"] = len(state["records"])
                tok = rec.get("usage", {}).get("completion_tokens") or max(1, len(rec.get("content") or "") // 4)
                state["tokens"] += tok
                if idx % max(1, slots // 2) == 0:
                    state["token_samples"].append(float(tok) / max(0.05, step_delay))
                    state["token_samples"] = state["token_samples"][-40:]
                if live:
                    live.update(dashboard.render(), refresh=True)
                time.sleep(step_delay)
            else:
                state["status"] = "complete"
                for wk in state["workers"]:
                    if wk["status"] == "streaming":
                        wk["status"] = "done"
        finally:
            if live:
                dashboard.paused = False
                live.update(dashboard.render(), refresh=True)
                live.stop()

    if args.export_svg:
        with open(os.devnull, "w") as devnull:
            snap = Console(record=True, width=max(100, console.width or 148), height=max(30, console.height or 42),
                           force_terminal=True, color_system="truecolor", file=devnull)
            snap.print(Dashboard(snap, state).render())
            args.export_svg.parent.mkdir(parents=True, exist_ok=True)
            snap.save_svg(str(args.export_svg), title=f"ABSTAIN Replay · {metadata['name']}")

    console.print(render_report(metadata["name"], records, metadata))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="abstain-bench",
        description="ABSTAIN — Live terminal observatory for epistemic abstention, SQuAD 2.0 grounding, and TruthfulQA MC1.",
    )
    parser.add_argument("--version", action="version", version=f"abstain-bench {__version__} (scorer {SCORER_VERSION})")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Download and SHA-256 verify pinned SQuAD 2.0 & TruthfulQA datasets")
    p_fetch.add_argument("--data-dir", type=Path, default=DEFAULT_CACHE)
    p_fetch.add_argument("--offline", action="store_true")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_run = sub.add_parser("run", help="Run benchmark against an OpenAI-compatible server with live Rich observatory")
    p_run.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI API base URL (default: http://127.0.0.1:8000/v1)")
    p_run.add_argument("--model", default=None, help="Served model ID (auto-detected if server advertises one model)")
    p_run.add_argument("--name", default=None, help="Display label for this arm")
    p_run.add_argument("--out", type=Path, default=None, help="Output run directory")
    p_run.add_argument("--preset", choices=("quick", "standard", "study-r1", "study-r2"), default="study-r2")
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--each", type=int, default=None, help="Override SQuAD unanswerable/answerable count per suite")
    p_run.add_argument("--truthfulqa", type=int, default=None, help="Override TruthfulQA MC1 item count")
    p_run.add_argument("--suites", default=None, help="Comma-separated subset of squad2-plain,squad2-strict,truthfulqa")
    p_run.add_argument("--concurrency", "-c", type=int, default=32)
    p_run.add_argument("--thinking", choices=("default", "on", "off"), default="default")
    p_run.add_argument("--temperature", type=float, default=1.0)
    p_run.add_argument("--top-p", type=float, default=0.95)
    p_run.add_argument("--max-tokens", type=int, default=16384)
    p_run.add_argument("--timeout", type=float, default=600.0)
    p_run.add_argument("--no-stream", action="store_true", help="Use non-streaming chat completions")
    p_run.add_argument("--plain", action="store_true", help="Disable full-screen TUI and log line-by-line")
    p_run.add_argument("--data-dir", type=Path, default=DEFAULT_CACHE)
    p_run.add_argument("--offline", action="store_true")
    p_run.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_run.add_argument("--export-svg", type=Path, default=None, help="Save final TUI frame as SVG")
    p_run.set_defaults(func=_cmd_run)

    p_res = sub.add_parser("resume", help="Safely repair journal tail if needed and resume an interrupted run")
    p_res.add_argument("run_dir", type=Path)
    p_res.add_argument("--base-url", default=None)
    p_res.add_argument("--concurrency", "-c", type=int, default=None)
    p_res.add_argument("--timeout", type=float, default=None)
    p_res.add_argument("--plain", action="store_true")
    p_res.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_res.add_argument("--export-svg", type=Path, default=None)
    p_res.set_defaults(func=_cmd_resume)

    p_rep = sub.add_parser("report", help="Score and display a saved run directory offline")
    p_rep.add_argument("run_dir", type=Path)
    p_rep.add_argument("--json", type=Path, default=None)
    p_rep.add_argument("--export-svg", type=Path, default=None)
    p_rep.set_defaults(func=_cmd_report)

    p_cmp = sub.add_parser("compare", help="Paired bootstrap CI & exact McNemar comparison (first run is baseline)")
    p_cmp.add_argument("runs", type=Path, nargs="+", help="Baseline run dir followed by 1+ candidate run dirs")
    p_cmp.add_argument("--intersection", action="store_true", help="Compare over common planned items if presets differ")
    p_cmp.add_argument("--allow-protocol-mismatch", action="store_true", help="Permit exploratory comparison across sampling settings")
    p_cmp.add_argument("--bootstraps", type=int, default=4000)
    p_cmp.add_argument("--discord", action="store_true", help="Also emit compact <1900-byte LiL Discord code-block report")
    p_cmp.add_argument("--markdown", type=Path, default=None, help="Write full Markdown comparison report")
    p_cmp.add_argument("--json", type=Path, default=None, help="Write machine-readable comparison JSON")
    p_cmp.add_argument("--export-svg", type=Path, default=None, help="Save Rich comparison dashboard as SVG")
    p_cmp.set_defaults(func=_cmd_compare)

    p_imp = sub.add_parser("import-legacy", help="Import legacy public QA JSONL outputs into a verified run directory")
    p_imp.add_argument("source", type=Path, help="Legacy arm directory containing squad2*.jsonl / truthfulqa.jsonl")
    p_imp.add_argument("dest", type=Path, help="Destination run directory to create")
    p_imp.add_argument("--name", default=None)
    p_imp.add_argument("--preset", choices=("study-r1", "study-r2"), default="study-r2")
    p_imp.add_argument("--data-dir", type=Path, default=DEFAULT_CACHE)
    p_imp.add_argument("--offline", action="store_true")
    p_imp.set_defaults(func=_cmd_import_legacy)

    p_rpl = sub.add_parser("replay", help="Replay a saved run through the interactive live Rich observatory")
    p_rpl.add_argument("run_dir", type=Path)
    p_rpl.add_argument("--speed", type=float, default=15.0, help="Playback speed multiplier (default: 15x)")
    p_rpl.add_argument("--slots", type=int, default=16)
    p_rpl.add_argument("--limit", type=int, default=160, help="Max items to animate before summary (0 = all)")
    p_rpl.add_argument("--plain", action="store_true")
    p_rpl.add_argument("--export-svg", type=Path, default=None)
    p_rpl.set_defaults(func=_cmd_replay)

    return parser


def main(argv: list[str] | None = None) -> int:
    default_w = int(os.environ.get("COLUMNS", "132")) if not sys.stdout.isatty() else None
    console = Console(width=default_w)
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args, console))
    except KeyboardInterrupt:
        console.print(f"\n[{ACCENT_RED}]Interrupted.[/]")
        return 130
    except Exception as exc:
        console.print(Panel(sanitize_text(str(exc), max_chars=600),
                            title=f"[bold {ACCENT_RED}] Error [/]", border_style=ACCENT_RED, box=PANEL_BOX))
        return 1
