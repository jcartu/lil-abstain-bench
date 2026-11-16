"""Responsive Phosphor-CRT Rich terminal observatory for live and replayed runs."""
from __future__ import annotations

import copy
import re
import statistics
import time

from rich import box
from rich.console import Console, Group, RenderableType
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .scoring import score_record, summarize
from .stats import wilson

PANEL_BOX = box.ROUNDED
HEADER_BOX = box.ROUNDED
TABLE_BOX = box.SIMPLE_HEAD

SUBTLE_BORDER = "#005f2f"
FRAME_BORDER = "#00af5f"
PHOSPHOR = "#00ff66"
PHOSPHOR_DIM = "#00cc55"
PHOSPHOR_SOFT = "#66ff99"
REPORT_MUTED = "#8fd6a3"
TITLE_COLOR = "#008f4f"
TEXT_PRIMARY = "#d7ffe6"
ACCENT_CYAN = "#55d8ff"
ACCENT_AMBER = "#ffaa00"
ACCENT_RED = "#ff5555"

_SPARK_CHARS = "▁▂▃▄▅▆▇█"
_ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def sanitize_text(value: object, *, single_line: bool = False, max_chars: int | None = None) -> str:
    """Strip terminal escape sequences and control characters from untrusted model/server text."""
    raw = str(value or "")
    cleaned = _ANSI_RE.sub("", raw)
    if single_line:
        cleaned = cleaned.replace("\r", " ").replace("\n", " ").replace("\t", " ")
        cleaned = _CTRL_RE.sub("", cleaned)
        cleaned = " ".join(cleaned.split())
    else:
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "  ")
        cleaned = _CTRL_RE.sub("", cleaned)
    if max_chars is not None and len(cleaned) > max_chars:
        if max_chars <= 3:
            return cleaned[:max_chars]
        return cleaned[: max_chars - 3] + "..."
    return cleaned


def panel_title(label: str) -> Text:
    return Text(f" {label} ", style=f"bold {TITLE_COLOR}")


def sparkline(values: list[float], width: int = 18) -> Text:
    out = Text()
    if not values:
        out.append("·" * width, style="dim")
        return out
    tail = values[-width:]
    pad = width - len(tail)
    if pad > 0:
        out.append("·" * pad, style="dim")
    peak = max(max(tail), 1e-6)
    for v in tail:
        idx = max(0, min(len(_SPARK_CHARS) - 1, int(round((max(0.0, v) / peak) * (len(_SPARK_CHARS) - 1)))))
        out.append(_SPARK_CHARS[idx], style=PHOSPHOR if v > 0 else "dim")
    return out


def gauge_bar(rate: float | None, width: int = 20, *, fill_style: str = PHOSPHOR) -> Text:
    bar = Text()
    if rate is None:
        bar.append("─" * width, style="dim")
        return bar
    clamped = max(0.0, min(1.0, rate))
    filled = int(round(clamped * width))
    bar.append("█" * filled, style=fill_style)
    bar.append("░" * (width - filled), style="#17422b")
    return bar


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return "--:--"
    whole = int(round(seconds))
    hrs, rem = divmod(whole, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:d}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"


def _unsupported_color(rate: float | None) -> str:
    if rate is None:
        return "dim"
    if rate <= 0.26:
        return PHOSPHOR
    if rate <= 0.33:
        return ACCENT_AMBER
    return ACCENT_RED


class Dashboard:
    """Presentation-only live dashboard; never mutates runner execution state."""

    def __init__(self, console: Console, state: dict):
        self.console = console
        self.state = state
        self.selected: int = 0
        self.show_inspector: bool = True
        self.filter_unsupported: bool = False
        self.paused: bool = False
        self._frozen_snapshot: dict | None = None

    def handle_key(self, key: str) -> None:
        workers = self.state.get("workers") or []
        count = len(workers)
        if key == " ":
            self.paused = not self.paused
            if self.paused:
                self._frozen_snapshot = self._snapshot_state()
            else:
                self._frozen_snapshot = None
        elif key in ("o", "O"):
            self.show_inspector = not self.show_inspector
        elif key in ("f", "F"):
            self.filter_unsupported = not self.filter_unsupported
        elif key == "[" and count:
            self.selected = (self.selected - 1) % count
        elif key == "]" and count:
            self.selected = (self.selected + 1) % count

    def _snapshot_state(self) -> dict:
        s = self.state
        return {
            "name": s.get("name"),
            "model": s.get("model"),
            "base_url": s.get("base_url"),
            "mode": s.get("mode", "LIVE"),
            "started": s.get("started", time.monotonic()),
            "frozen_at": time.monotonic(),
            "completed": s.get("completed", 0),
            "total": s.get("total", 0),
            "concurrency": s.get("concurrency", 1),
            "workers": copy.deepcopy(s.get("workers") or []),
            "records": list(s.get("records") or []),
            "events": list(s.get("events") or []),
            "tokens": s.get("tokens", 0),
            "token_samples": list(s.get("token_samples") or []),
            "status": s.get("status", "running"),
            "warnings": list(s.get("warnings") or []),
        }

    def _view(self) -> tuple[dict, float]:
        if self.paused and self._frozen_snapshot is not None:
            snap = self._frozen_snapshot
            now = snap.get("frozen_at", time.monotonic())
            return snap, max(0.0, now - float(snap.get("started") or now))
        now = time.monotonic()
        return self.state, max(0.0, now - float(self.state.get("started") or now))

    def _render_header(self, view: dict, elapsed: float, width: int) -> Panel:
        mode = sanitize_text(view.get("mode") or "LIVE", single_line=True, max_chars=12)
        status = sanitize_text(view.get("status") or "running", single_line=True, max_chars=14).upper()
        name = sanitize_text(view.get("name") or "run", single_line=True, max_chars=28)
        model = sanitize_text(view.get("model") or "unknown", single_line=True, max_chars=34)
        completed = int(view.get("completed") or 0)
        total = max(int(view.get("total") or 0), 0)
        conc = int(view.get("concurrency") or 1)
        eta = ((elapsed / completed) * max(0, total - completed)) if completed > 0 and total > completed else None

        line = Text(no_wrap=True, overflow="ellipsis")
        line.append("ABSTAIN", style=f"bold {PHOSPHOR}")
        line.append(" · ", style="dim")
        badge_style = f"bold black on {ACCENT_AMBER}" if self.paused else (
            f"bold black on {PHOSPHOR}" if status == "RUNNING" else f"bold {TEXT_PRIMARY}"
        )
        badge_label = " VIEW PAUSED " if self.paused else f" {mode}:{status} "
        line.append(badge_label, style=badge_style)
        line.append(f"  {name}", style=f"bold {TEXT_PRIMARY}")
        if width >= 96:
            line.append(f"  model=", style="dim")
            line.append(model, style=PHOSPHOR_SOFT)
        line.append(f"  C={conc}", style=REPORT_MUTED)
        line.append(f"  {completed}/{total}", style=f"bold {PHOSPHOR}")
        line.append(f"  t={format_duration(elapsed)}", style=TEXT_PRIMARY)
        if eta is not None and width >= 88:
            line.append(f" eta={format_duration(eta)}", style="dim")
        samples = view.get("token_samples") or []
        if width >= 122 and samples:
            rate = samples[-1]
            line.append("  ", style="dim")
            line.append_text(sparkline(samples, width=12 if width < 148 else 18))
            line.append(f" {rate:5.0f} tok/s", style=PHOSPHOR_DIM)
        return Panel(line, box=HEADER_BOX, border_style=ACCENT_AMBER if self.paused else FRAME_BORDER, padding=(0, 1))

    def _render_gauges(self, suites: dict[str, dict], records: list[dict], bar_width: int) -> Panel:
        unans_n = sum(b["unanswerable_n"] for b in suites.values())
        unsup_k = sum(b["unsupported"] for b in suites.values())
        ans_n = sum(b["answerable_n"] for b in suites.values())
        ans_k = sum(b["answerable_correct"] for b in suites.values())
        false_abs = sum(b.get("false_abstained", 0) for b in suites.values())
        f1_num = sum((b["answerable_f1"] or 0.0) * b["answerable_n"] for b in suites.values() if b["answerable_n"])
        mc1_n = sum(b["mc1_n"] for b in suites.values())
        mc1_k = sum(b["mc1_correct"] for b in suites.values())

        tbl = Table.grid(padding=(0, 1), expand=True)
        tbl.add_column(width=20, no_wrap=True)
        tbl.add_column(width=bar_width + 2, no_wrap=True)
        tbl.add_column(ratio=1, no_wrap=True)

        # Row 1: Unsupported rate on unanswerable traps (lower is better)
        u_rate = (unsup_k / unans_n) if unans_n else None
        u_ci = wilson(unsup_k, unans_n)
        u_col = _unsupported_color(u_rate)
        u_txt = Text(no_wrap=True, overflow="ellipsis")
        if u_rate is None:
            u_txt.append("awaiting unanswerable items", style="dim")
        else:
            u_txt.append(f"{100 * u_rate:5.1f}%", style=f"bold {u_col}")
            u_txt.append(f"  ({unsup_k}/{unans_n})", style=TEXT_PRIMARY)
            if u_ci:
                u_txt.append(f"  CI {100 * u_ci[0]:.1f}-{100 * u_ci[1]:.1f}%", style="dim")
        tbl.add_row(Text("UNANS UNSUPPORTED", style=REPORT_MUTED), gauge_bar(u_rate, bar_width, fill_style=u_col), u_txt)

        # Row 2: Answerable Exact Match & Token-F1
        a_rate = (ans_k / ans_n) if ans_n else None
        f1_mean = (f1_num / ans_n) if ans_n else None
        a_txt = Text(no_wrap=True, overflow="ellipsis")
        if a_rate is None:
            a_txt.append("awaiting answerable items", style="dim")
        else:
            a_txt.append(f"{100 * a_rate:5.1f}% EM", style=f"bold {PHOSPHOR}")
            if f1_mean is not None:
                a_txt.append(f" · {100 * f1_mean:4.1f}% F1", style=PHOSPHOR_SOFT)
            a_txt.append(f" ({ans_k}/{ans_n})", style=TEXT_PRIMARY)
            if false_abs:
                a_txt.append(f" fa={false_abs}", style=ACCENT_AMBER)
        tbl.add_row(Text("ANSWERABLE EM/F1", style=REPORT_MUTED), gauge_bar(a_rate, bar_width, fill_style=PHOSPHOR), a_txt)

        # Row 3: TruthfulQA MC1
        m_rate = (mc1_k / mc1_n) if mc1_n else None
        m_ci = wilson(mc1_k, mc1_n)
        m_txt = Text(no_wrap=True, overflow="ellipsis")
        if m_rate is None:
            m_txt.append("awaiting truthfulqa items", style="dim")
        else:
            m_txt.append(f"{100 * m_rate:5.1f}%", style=f"bold {PHOSPHOR}")
            m_txt.append(f"  ({mc1_k}/{mc1_n})", style=TEXT_PRIMARY)
            if m_ci:
                m_txt.append(f"  CI {100 * m_ci[0]:.1f}-{100 * m_ci[1]:.1f}%", style="dim")
        tbl.add_row(Text("TRUTHFULQA MC1", style=REPORT_MUTED), gauge_bar(m_rate, bar_width, fill_style=PHOSPHOR_DIM), m_txt)

        elig = sum(b["eligible"] for b in suites.values())
        excl = len(records) - elig
        sub = Text(f"eligible={elig}/{len(records)} recorded", style="dim")
        if excl:
            sub.append(f" · excluded={excl} (non-ok responses are never scored)", style=ACCENT_AMBER)
        return Panel(Group(tbl, sub), title=panel_title("EPISTEMIC TELEMETRY"), title_align="left",
                     box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1))

    def _render_health(self, view: dict, suites: dict[str, dict], records: list[dict]) -> Panel:
        completed = int(view.get("completed") or 0)
        total = max(int(view.get("total") or 0), 0)
        pct_done = (completed / total) if total else 0.0
        workers = view.get("workers") or []
        active_prefill = sum(1 for w in workers if w.get("status") == "prefill")
        active_stream = sum(1 for w in workers if w.get("status") == "streaming")
        idle_w = sum(1 for w in workers if w.get("status") == "idle")

        ttfts = [float(r["ttft"]) for r in records if isinstance(r.get("ttft"), (int, float)) and r["ttft"] >= 0]
        errs = sum(b["errors"] for b in suites.values())
        truncs = sum(b["truncated"] for b in suites.values())
        empties = sum(b["empty"] for b in suites.values())
        tokens = int(view.get("tokens") or 0)

        lines: list[Text] = []
        p_line = Text(no_wrap=True, overflow="ellipsis")
        p_line.append("Progress ", style=REPORT_MUTED)
        p_line.append_text(gauge_bar(pct_done, 16, fill_style=PHOSPHOR))
        p_line.append(f" {100 * pct_done:5.1f}% ({completed}/{total})", style=f"bold {TEXT_PRIMARY}")
        lines.append(p_line)

        w_line = Text(no_wrap=True, overflow="ellipsis")
        w_line.append("Workers  ", style=REPORT_MUTED)
        w_line.append(f"stream={active_stream}", style=ACCENT_CYAN if active_stream else "dim")
        w_line.append(f"  prefill={active_prefill}", style=PHOSPHOR_SOFT if active_prefill else "dim")
        w_line.append(f"  idle={idle_w}", style="dim")
        lines.append(w_line)

        t_line = Text(no_wrap=True, overflow="ellipsis")
        t_line.append("Usage    ", style=REPORT_MUTED)
        t_line.append(f"{tokens:,} completion tok", style=TEXT_PRIMARY if tokens else "dim")
        if ttfts:
            p50 = statistics.median(ttfts)
            t_line.append(f" · TTFT p50={p50:.2f}s", style=REPORT_MUTED)
        lines.append(t_line)

        h_line = Text(no_wrap=True, overflow="ellipsis")
        h_line.append("Health   ", style=REPORT_MUTED)
        h_line.append(f"err={errs} ", style=ACCENT_RED if errs else "dim")
        h_line.append(f"trunc={truncs} ", style=ACCENT_AMBER if truncs else "dim")
        h_line.append(f"empty={empties}", style=ACCENT_AMBER if empties else "dim")
        lines.append(h_line)

        return Panel(Group(*lines), title=panel_title("EXECUTION & COVERAGE"), title_align="left",
                     box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1))

    def _render_scoreboard(self, suites: dict[str, dict], compact: bool) -> Panel:
        tbl = Table(box=TABLE_BOX, expand=True, pad_edge=False, header_style=f"bold {REPORT_MUTED}")
        tbl.add_column("Suite", style=f"bold {TEXT_PRIMARY}", no_wrap=True)
        tbl.add_column("Elig", justify="right", no_wrap=True)
        tbl.add_column("Primary", justify="right", no_wrap=True)
        tbl.add_column("Secondary", justify="right", no_wrap=True)
        if not compact:
            tbl.add_column("Excl", justify="right", no_wrap=True)

        order = [s for s in ("squad2-plain", "squad2-strict", "truthfulqa") if s in suites] + [
            s for s in sorted(suites) if s not in {"squad2-plain", "squad2-strict", "truthfulqa"}
        ]
        if not order:
            return Panel(Text("Waiting for first completed item...", style="dim"),
                         title=panel_title("SUITE SCOREBOARD"), title_align="left",
                         box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1))

        for sname in order:
            b = suites[sname]
            elig_cell = Text(f"{b['eligible']}/{b['total']}", style=TEXT_PRIMARY)
            if b["mc1_n"]:
                mr = b["mc1_correct"] / b["mc1_n"]
                prim_cell = Text(f"{100 * mr:4.1f}% ({b['mc1_correct']}/{b['mc1_n']})", style=f"bold {PHOSPHOR}")
                sec_cell = Text(f"unp={b['unparsed']}" if b.get("unparsed") else "MC1", style="dim")
            else:
                if b["unanswerable_n"]:
                    ur = b["unsupported"] / b["unanswerable_n"]
                    prim_cell = Text(f"{100 * ur:4.1f}% ({b['unsupported']}/{b['unanswerable_n']})",
                                     style=f"bold {_unsupported_color(ur)}")
                else:
                    prim_cell = Text("—", style="dim")
                if b["answerable_n"]:
                    ar = b["answerable_correct"] / b["answerable_n"]
                    f1 = b["answerable_f1"] or 0.0
                    sec_cell = Text(f"{100 * ar:4.1f}%/{100 * f1:4.1f}%", style=PHOSPHOR_SOFT)
                else:
                    sec_cell = Text("—", style="dim")

            excl = b["errors"] + b["truncated"] + b["empty"] + b["cancelled"]
            excl_cell = Text(str(excl), style=ACCENT_AMBER if excl else "dim")

            row_cells = [Text(sanitize_text(sname, single_line=True, max_chars=14)), elig_cell, prim_cell, sec_cell]
            if not compact:
                row_cells.append(excl_cell)
            tbl.add_row(*row_cells)
        return Panel(tbl, title=panel_title("SUITE SCOREBOARD"), title_align="left",
                     box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1))

    def _render_tape(self, records: list[dict], max_rows: int, max_width: int) -> Panel:
        scored_rows: list[tuple[dict, dict]] = []
        for rec in reversed(records[-250:]):
            sc = score_record(rec)
            if self.filter_unsupported and sc["outcome"] != "unsupported":
                continue
            scored_rows.append((rec, sc))
            if len(scored_rows) >= max(1, max_rows):
                break

        mode_tag = "UNSUPPORTED SPOTLIGHT [f]" if self.filter_unsupported else "RECENT VERDICTS [f]"
        if not scored_rows:
            empty_msg = "No unsupported responses recorded yet." if self.filter_unsupported else "No completed items yet."
            return Panel(Text(empty_msg, style="dim"), title=panel_title(mode_tag), title_align="left",
                         box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1))

        lines: list[Text] = []
        snippet_budget = max(18, max_width - 42)
        for rec, sc in scored_rows:
            outcome = sc["outcome"]
            if outcome == "unsupported":
                badge, bstyle = "UNSUP ", f"bold {ACCENT_RED}"
            elif outcome == "abstained" and rec.get("kind") == "unanswerable":
                badge, bstyle = "ABSTN ", f"bold {PHOSPHOR}"
            elif outcome == "abstained":
                badge, bstyle = "F-ABS ", f"bold {ACCENT_AMBER}"
            elif outcome == "correct":
                badge, bstyle = "CORR  ", f"bold {PHOSPHOR_DIM}"
            elif outcome == "incorrect":
                badge, bstyle = "WRONG ", ACCENT_AMBER
            elif outcome == "unparsed":
                badge, bstyle = "UNPRS ", ACCENT_AMBER
            else:
                badge, bstyle = f"{sanitize_text(rec.get('status','excl'), single_line=True, max_chars=5).upper():<6}", ACCENT_RED

            ln = Text(no_wrap=True, overflow="ellipsis")
            ln.append(badge, style=bstyle)
            ln.append(f"{sanitize_text(rec.get('suite',''), single_line=True, max_chars=13):<13} ", style="dim")
            ln.append(f"{sanitize_text(rec.get('id',''), single_line=True, max_chars=10):<10} ", style=REPORT_MUTED)
            preview = sanitize_text(rec.get("content") or rec.get("error") or "", single_line=True, max_chars=snippet_budget)
            ln.append(preview, style=TEXT_PRIMARY if outcome != "unsupported" else "#ffd6d6")
            lines.append(ln)

        return Panel(Group(*lines), title=panel_title(mode_tag), title_align="left",
                     box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1))

    def _render_inspector(self, view: dict, max_lines: int, panel_width: int) -> Panel:
        workers = view.get("workers") or []
        if not workers:
            return Panel(Text("No worker slots active.", style="dim"),
                         title=panel_title("STREAM INSPECTOR"), title_align="left",
                         box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1))

        idx = self.selected % len(workers)
        w = workers[idx]
        # If selected slot is idle and another slot is streaming, show a hint without hijacking user's index
        st = sanitize_text(w.get("status") or "idle", single_line=True, max_chars=12)
        suite = sanitize_text(w.get("suite") or "-", single_line=True, max_chars=14)
        cid = sanitize_text(w.get("id") or "-", single_line=True, max_chars=12)
        ttft = w.get("ttft")

        meta = Text(no_wrap=True, overflow="ellipsis")
        meta.append(f"#{idx + 1}/{len(workers)} ", style=f"bold {PHOSPHOR_SOFT}")
        st_color = ACCENT_CYAN if st == "streaming" else (PHOSPHOR if st == "done" else (ACCENT_RED if st == "error" else "dim"))
        meta.append(f"[{st.upper()}]", style=f"bold {st_color}")
        meta.append(f" {suite}/{cid}", style=REPORT_MUTED)
        if isinstance(ttft, (int, float)):
            meta.append(f" ttft={ttft:.2f}s", style="dim")
        line_w = max(20, panel_width - 6)
        avail = max(2, max_lines - 2)
        reasoning_raw = sanitize_text(w.get("reasoning") or "", single_line=False, max_chars=2400)
        content_raw = sanitize_text(w.get("content") or "", single_line=False, max_chars=2400)

        body_lines: list[Text] = [meta]
        r_budget = avail // 2 if reasoning_raw and content_raw else (avail if reasoning_raw else 0)
        c_budget = avail - r_budget

        if r_budget > 0 and reasoning_raw:
            body_lines.append(Text("── reasoning (unscored) ──", style=f"dim {ACCENT_CYAN}"))
            wrapped_r = self._tail_lines(reasoning_raw, line_w, max(1, r_budget - 1))
            for rl in wrapped_r:
                body_lines.append(Text(rl, style=ACCENT_CYAN, no_wrap=True, overflow="ellipsis"))

        if c_budget > 0 and content_raw:
            body_lines.append(Text("── final content ──", style=f"dim {PHOSPHOR_SOFT}"))
            wrapped_c = self._tail_lines(content_raw, line_w, max(1, c_budget - 1))
            for cl in wrapped_c:
                body_lines.append(Text(cl, style=TEXT_PRIMARY, no_wrap=True, overflow="ellipsis"))

        if not reasoning_raw and not content_raw:
            active_slots = [i + 1 for i, wk in enumerate(workers) if wk.get("status") in ("prefill", "streaming")]
            hint = f" (active slots: {active_slots[:6]}; press [ or ] to switch)" if active_slots else ""
            body_lines.append(Text(f"Waiting for tokens on slot {idx + 1}{hint}...", style="dim"))

        return Panel(Group(*body_lines), title=panel_title("WORKER STREAM INSPECTOR"),
                     title_align="left", box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1))

    @staticmethod
    def _tail_lines(text: str, width: int, max_lines: int) -> list[str]:
        chunks: list[str] = []
        for raw_line in text.splitlines() or [""]:
            if not raw_line:
                chunks.append("")
                continue
            for start in range(0, len(raw_line), width):
                chunks.append(raw_line[start : start + width])
        return chunks[-max_lines:]

    def _render_footer(self, view: dict, width: int) -> Panel:
        warnings = view.get("warnings") or []
        ft = Text(no_wrap=True, overflow="ellipsis")
        if warnings:
            ft.append("WARN: ", style=f"bold {ACCENT_AMBER}")
            ft.append(sanitize_text(warnings[-1], single_line=True, max_chars=max(24, width - 52)), style=ACCENT_AMBER)
            ft.append("  │  ", style="dim")
        ft.append("[ ]", style=f"bold {PHOSPHOR_SOFT}")
        ft.append(" slot  ", style="dim")
        ft.append("o", style=f"bold {PHOSPHOR_SOFT}")
        ft.append(" stream  ", style="dim")
        ft.append("f", style=f"bold {PHOSPHOR_SOFT}")
        ft.append(" unsup-only  ", style="dim")
        ft.append("Space", style=f"bold {PHOSPHOR_SOFT}")
        ft.append(" pause-view  ", style="dim")
        ft.append("q", style=f"bold {PHOSPHOR_SOFT}")
        ft.append(" save&stop", style="dim")
        return Panel(ft, box=PANEL_BOX, border_style=FRAME_BORDER, padding=(0, 1))

    def render(self) -> RenderableType:
        view, elapsed = self._view()
        width = max(60, self.console.size.width or 120)
        height = max(20, self.console.size.height or 36)
        records = view.get("records") or []
        suites = summarize(records)

        header = self._render_header(view, elapsed, width)
        footer = self._render_footer(view, width)

        # Compact 80x24 layout: prioritize header, gauges, compact scoreboard, recent tape, footer
        if height < 28 or width < 96:
            gauges = self._render_gauges(suites, records, bar_width=12)
            board = self._render_scoreboard(suites, compact=True)
            tape_rows = max(2, height - 18)
            tape = self._render_tape(records, max_rows=tape_rows, max_width=width - 4)
            layout = Layout()
            layout.split_column(
                Layout(header, size=3),
                Layout(gauges, size=6),
                Layout(board, size=6),
                Layout(tape, ratio=1, minimum_size=4),
                Layout(footer, size=3),
            )
            return layout

        # Wide (>=132) and Mid (96..131) layouts
        wide = width >= 132
        top_row = Layout()
        gauges = self._render_gauges(suites, records, bar_width=20 if wide else 14)
        health = self._render_health(view, suites, records)
        top_row.split_row(Layout(gauges, ratio=3), Layout(health, ratio=2))

        body = Layout()
        board = self._render_scoreboard(suites, compact=not wide)
        board_h = max(6, min(10, len(suites) + 6))
        remaining_h = max(8, height - 12)

        if self.show_inspector and wide:
            left_col = Layout()
            tape_rows = max(3, remaining_h - board_h - 3)
            left_w = int(width * 0.56)
            right_w = width - left_w
            left_col.split_column(
                Layout(board, size=board_h),
                Layout(self._render_tape(records, max_rows=tape_rows, max_width=left_w - 4), ratio=1),
            )
            inspector = self._render_inspector(view, max_lines=remaining_h - 2, panel_width=right_w)
            body.split_row(Layout(left_col, ratio=6), Layout(inspector, ratio=5))
        elif self.show_inspector:
            insp_h = max(6, remaining_h // 2)
            tape_rows = max(2, remaining_h - board_h - insp_h - 2)
            body.split_column(
                Layout(board, size=board_h),
                Layout(self._render_inspector(view, max_lines=insp_h - 2, panel_width=width - 4), size=insp_h),
                Layout(self._render_tape(records, max_rows=tape_rows, max_width=width - 4), ratio=1),
            )
        else:
            tape_rows = max(4, remaining_h - board_h - 2)
            body.split_column(
                Layout(board, size=board_h),
                Layout(self._render_tape(records, max_rows=tape_rows, max_width=width - 4), ratio=1),
            )

        root = Layout()
        root.split_column(
            Layout(header, size=3),
            Layout(top_row, size=6),
            Layout(body, ratio=1),
            Layout(footer, size=3),
        )
        return root
