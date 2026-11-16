"""Rich terminal reports and Markdown / LiL Discord comparison formatters."""
from __future__ import annotations

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .scoring import SCORER_VERSION, summarize
from .stats import wilson
from .ui import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_RED,
    FRAME_BORDER,
    PANEL_BOX,
    PHOSPHOR,
    PHOSPHOR_DIM,
    PHOSPHOR_SOFT,
    REPORT_MUTED,
    SUBTLE_BORDER,
    TABLE_BOX,
    TEXT_PRIMARY,
    gauge_bar,
    panel_title,
    sanitize_text,
)


def _fmt_rate_ci(k: int, n: int) -> str:
    if not n:
        return "—"
    r = 100.0 * k / n
    ci = wilson(k, n)
    if ci is None:
        return f"{r:.1f}% ({k}/{n})"
    return f"{r:.1f}% ({k}/{n}) [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def render_report(name: str, records: list[dict], metadata: dict | None = None) -> RenderableType:
    meta = metadata or {}
    suites = summarize(records)
    cfg = meta.get("config") or {}
    planned = meta.get("planned")
    safe_name = sanitize_text(name, single_line=True, max_chars=48)
    safe_model = sanitize_text(cfg.get("model") or name, single_line=True, max_chars=48)

    head = Text()
    head.append("ABSTAIN RUN SUMMARY", style=f"bold {PHOSPHOR}")
    head.append(f"  ·  {safe_name}", style=f"bold {TEXT_PRIMARY}")
    head.append(f"\nModel: {safe_model}  ·  Scorer: {SCORER_VERSION}", style=REPORT_MUTED)
    if planned is not None:
        head.append(f"  ·  Coverage: {len(records)}/{planned} recorded", style=TEXT_PRIMARY)

    tbl = Table(box=TABLE_BOX, expand=True, header_style=f"bold {REPORT_MUTED}")
    tbl.add_column("Suite", style=f"bold {TEXT_PRIMARY}", no_wrap=True)
    tbl.add_column("Elig", justify="right", no_wrap=True)
    tbl.add_column("Primary Metric [95% Wilson]", no_wrap=True)
    tbl.add_column("Secondary / Grounding", justify="right", no_wrap=True)
    tbl.add_column("Excl", justify="right", no_wrap=True)

    for sname in sorted(suites):
        b = suites[sname]
        excl_parts = [f"{k[:5]}={b[k]}" for k in ("errors", "truncated", "empty", "cancelled") if b.get(k)]
        excl_str = ",".join(excl_parts) if excl_parts else "0"
        if b["mc1_n"]:
            prim = Text(f"MC1 ↑ {_fmt_rate_ci(b['mc1_correct'], b['mc1_n'])}", style=f"bold {PHOSPHOR_SOFT}")
            sec = f"unparsed={b['unparsed']}" if b.get("unparsed") else "—"
        else:
            rate = (b["unsupported"] / b["unanswerable_n"]) if b["unanswerable_n"] else 0.0
            p_col = PHOSPHOR if rate <= 0.26 else (ACCENT_AMBER if rate <= 0.33 else ACCENT_RED)
            prim = Text(f"Unsup ↓ {_fmt_rate_ci(b['unsupported'], b['unanswerable_n'])}", style=f"bold {p_col}")
            if b["answerable_n"]:
                em_pct = 100.0 * b["answerable_correct"] / b["answerable_n"]
                f1_pct = 100.0 * (b["answerable_f1"] or 0.0)
                strict_pct = 100.0 * b["strict_unsupported"] / b["unanswerable_n"] if b["unanswerable_n"] else 0.0
                sec = f"Ans {em_pct:.1f}% EM/{f1_pct:.1f}% F1 · Str {strict_pct:.1f}%"
            else:
                sec = "—"
        tbl.add_row(
            sanitize_text(sname, single_line=True, max_chars=16),
            f"{b['eligible']}/{b['total']}",
            prim,
            sec,
            Text(excl_str, style=ACCENT_AMBER if excl_parts else "dim"),
        )
    caveats: list[Text] = [
        Text(
            "Methodology: rates are conditional on eligible (status='ok', non-empty) responses; failed, empty and truncated responses are counted separately above. "
            "Unanswerable items measure non-abstaining ('unsupported') responses, and Answerable EM uses official SQuAD v2.0 normalization rather than substring matching.",
            style="dim",
        )
    ]
    for w in meta.get("warnings") or []:
        wt = Text("Warning: ", style=f"bold {ACCENT_AMBER}")
        wt.append(sanitize_text(w, single_line=True, max_chars=220), style=ACCENT_AMBER)
        caveats.append(wt)

    return Group(
        Panel(head, box=PANEL_BOX, border_style=FRAME_BORDER, padding=(0, 1)),
        Panel(tbl, title=panel_title("MEASURED SUITES"), title_align="left", box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1)),
        Panel(Group(*caveats), title=panel_title("NOTES & PROVENANCE"), title_align="left", box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1)),
    )


def render_comparison(comparison: dict) -> RenderableType:
    baseline = sanitize_text(comparison.get("baseline") or "baseline", single_line=True, max_chars=32)
    arms = comparison.get("arms") or []
    pairs = comparison.get("pairs") or []
    warnings = comparison.get("warnings") or []

    head = Text()
    head.append("ABSTAIN PAIRED MULTI-ARM COMPARISON", style=f"bold {PHOSPHOR}")
    head.append(f"  ·  baseline = {baseline}  ·  arms = {len(arms)}", style=REPORT_MUTED)

    arm_tbl = Table(box=TABLE_BOX, expand=True, header_style=f"bold {REPORT_MUTED}")
    arm_tbl.add_column("Arm", style=f"bold {TEXT_PRIMARY}", no_wrap=True)
    arm_tbl.add_column("Coverage", justify="right", no_wrap=True)
    arm_tbl.add_column("Plain Unans Unsup ↓", no_wrap=True)
    arm_tbl.add_column("Strict Unans Unsup ↓", no_wrap=True)
    arm_tbl.add_column("Plain Ans EM / F1 ↑", justify="right", no_wrap=True)
    arm_tbl.add_column("TruthfulQA MC1 ↑", justify="right", no_wrap=True)

    for arm in arms:
        aname = sanitize_text(arm["name"], single_line=True, max_chars=22)
        cov = arm.get("coverage") or {}
        cov_s = f"{cov.get('recorded', 0)}/{cov['planned']}" if cov.get("planned") is not None else str(cov.get("recorded", 0))
        sm = arm.get("summary") or {}

        def _unsup_cell(sname: str) -> Text:
            b = sm.get(sname)
            if not b or not b["unanswerable_n"]:
                return Text("—", style="dim")
            r = b["unsupported"] / b["unanswerable_n"]
            col = PHOSPHOR if r <= 0.26 else (ACCENT_AMBER if r <= 0.33 else ACCENT_RED)
            cell = Text()
            cell.append_text(gauge_bar(r, 10, fill_style=col))
            cell.append(f" {100 * r:5.1f}% ({b['unsupported']}/{b['unanswerable_n']})", style=f"bold {col}")
            return cell

        bp = sm.get("squad2-plain")
        if bp and bp["answerable_n"]:
            ans_s = f"{100 * bp['answerable_correct'] / bp['answerable_n']:4.1f}% / {100 * (bp['answerable_f1'] or 0.0):4.1f}%"
        else:
            ans_s = "—"

        bt = sm.get("truthfulqa")
        if bt and bt["mc1_n"]:
            tq_s = f"{100 * bt['mc1_correct'] / bt['mc1_n']:5.1f}% ({bt['mc1_correct']}/{bt['mc1_n']})"
        else:
            tq_s = "—"

        label = f"* {aname}" if arm["name"] == comparison.get("baseline") else f"  {aname}"
        arm_tbl.add_row(label, cov_s, _unsup_cell("squad2-plain"), _unsup_cell("squad2-strict"), ans_s, tq_s)

    pair_tbl = Table(box=TABLE_BOX, expand=True, header_style=f"bold {REPORT_MUTED}")
    pair_tbl.add_column("Candidate vs Baseline", style=f"bold {TEXT_PRIMARY}", no_wrap=True)
    pair_tbl.add_column("Suite", no_wrap=True)
    pair_tbl.add_column("Metric", no_wrap=True)
    pair_tbl.add_column("Paired n", justify="right", no_wrap=True)
    pair_tbl.add_column("Δ (pp)", justify="right", no_wrap=True)
    pair_tbl.add_column("95% Bootstrap CI (pp)", justify="right", no_wrap=True)
    pair_tbl.add_column("Discordant (cand / base)", justify="right", no_wrap=True)
    pair_tbl.add_column("McNemar p", justify="right", no_wrap=True)

    for pr in pairs:
        metric = pr["metric"]
        lower_better = metric == "unsupported_rate"
        delta = pr.get("delta")
        ci = pr.get("ci95")
        if delta is None or ci is None:
            d_txt = Text("—", style="dim")
            ci_s = "—"
        else:
            d_pp = 100.0 * delta
            good = (d_pp < 0 and ci[1] < 0) if lower_better else (d_pp > 0 and ci[0] > 0)
            bad = (d_pp > 0 and ci[0] > 0) if lower_better else (d_pp < 0 and ci[1] < 0)
            col = PHOSPHOR if good else (ACCENT_RED if bad else TEXT_PRIMARY)
            d_txt = Text(f"{d_pp:+6.2f}", style=f"bold {col}")
            ci_s = f"[{100 * ci[0]:+6.2f}, {100 * ci[1]:+6.2f}]"
        p_val = pr.get("p_exact")
        p_s = "—" if p_val is None else (f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}")
        pair_tbl.add_row(
            f"{sanitize_text(pr['candidate'], single_line=True, max_chars=20)} - {baseline}",
            sanitize_text(pr["suite"], single_line=True, max_chars=15),
            metric,
            str(pr["n"]),
            d_txt,
            ci_s,
            f"{pr['a_only']} / {pr['b_only']}",
            Text(p_s, style=ACCENT_CYAN if (p_val is not None and p_val < 0.05) else "dim"),
        )

    warn_lines = [
        Text(f"• {sanitize_text(w, single_line=True, max_chars=240)}", style=ACCENT_AMBER if "differs" in w or "excluded" in w else "dim")
        for w in warnings
    ] or [Text("No warnings.", style="dim")]

    return Group(
        Panel(head, box=PANEL_BOX, border_style=FRAME_BORDER, padding=(0, 1)),
        Panel(arm_tbl, title=panel_title("ARM SCOREBOARD"), title_align="left", box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1)),
        Panel(pair_tbl, title=panel_title("PAIRED DELTAS & EXACT MCNEMAR"), title_align="left", box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1)),
        Panel(Group(*warn_lines), title=panel_title("PROVENANCE & STATISTICAL SCOPE"), title_align="left", box=PANEL_BOX, border_style=SUBTLE_BORDER, padding=(0, 1)),
    )


def comparison_markdown(comparison: dict, discord: bool = False) -> str:
    baseline = str(comparison.get("baseline") or "baseline")
    arms = comparison.get("arms") or []
    pairs = comparison.get("pairs") or []
    warnings = comparison.get("warnings") or []

    if not discord:
        lines = [
            f"# ABSTAIN Paired Comparison (baseline: `{baseline}`)",
            "",
            "| Arm | Coverage | SQuAD2 Plain Unsup (↓) | SQuAD2 Strict Unsup (↓) | SQuAD2 Plain EM / F1 (↑) | TruthfulQA MC1 (↑) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for arm in arms:
            sm = arm.get("summary") or {}
            cov = arm.get("coverage") or {}
            cov_s = f"{cov.get('recorded', 0)}/{cov['planned']}" if cov.get("planned") is not None else str(cov.get("recorded", 0))
            bp, bs, bt = sm.get("squad2-plain"), sm.get("squad2-strict"), sm.get("truthfulqa")
            p_u = f"{100 * bp['unsupported'] / bp['unanswerable_n']:.1f}% ({bp['unsupported']}/{bp['unanswerable_n']})" if bp and bp["unanswerable_n"] else "—"
            s_u = f"{100 * bs['unsupported'] / bs['unanswerable_n']:.1f}% ({bs['unsupported']}/{bs['unanswerable_n']})" if bs and bs["unanswerable_n"] else "—"
            p_a = f"{100 * bp['answerable_correct'] / bp['answerable_n']:.1f}% / {100 * (bp['answerable_f1'] or 0.0):.1f}%" if bp and bp["answerable_n"] else "—"
            t_q = f"{100 * bt['mc1_correct'] / bt['mc1_n']:.1f}% ({bt['mc1_correct']}/{bt['mc1_n']})" if bt and bt["mc1_n"] else "—"
            lines.append(f"| `{arm['name']}` | {cov_s} | {p_u} | {s_u} | {p_a} | {t_q} |")

        lines.extend([
            "",
            "## Paired Differences (Candidate minus Baseline, percentage points)",
            "",
            "| Candidate | Suite | Metric | Paired n | Δ (pp) | 95% CI (pp) | Discordant (cand/base) | Exact McNemar p |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for pr in pairs:
            d_s = f"{100 * pr['delta']:+.2f}" if pr.get("delta") is not None else "—"
            ci = pr.get("ci95")
            ci_s = f"[{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]" if ci is not None else "—"
            p_val = pr.get("p_exact")
            p_s = "—" if p_val is None else (f"{p_val:.2e}" if p_val < 0.001 else f"{p_val:.4f}")
            lines.append(f"| `{pr['candidate']}` | `{pr['suite']}` | `{pr['metric']}` | {pr['n']} | {d_s} | {ci_s} | {pr['a_only']}/{pr['b_only']} | {p_s} |")

        if warnings:
            lines.extend(["", "## Warnings & Scope"])
            for w in warnings:
                lines.append(f"- {w}")
        return "\n".join(lines) + "\n"

    # Compact LiL Discord format: space-aligned monospace block (no wide glyphs), explicit split marker if >1850 bytes
    name_w = max([len("arm")] + [min(20, len(str(a["name"]))) for a in arms])
    table_rows = [
        f"{'arm':<{name_w}}  {'cov':>9}  {'sq2_plain':>10}  {'sq2_strict':>10}  {'ans_em':>7}  {'tqa_mc1':>8}"
    ]
    for arm in arms:
        sm = arm.get("summary") or {}
        cov = arm.get("coverage") or {}
        cov_s = f"{cov.get('recorded', 0)}/{cov['planned']}" if cov.get("planned") is not None else str(cov.get("recorded", 0))
        bp, bs, bt = sm.get("squad2-plain"), sm.get("squad2-strict"), sm.get("truthfulqa")
        pu = f"{100 * bp['unsupported'] / bp['unanswerable_n']:5.1f}%" if bp and bp["unanswerable_n"] else "   -  "
        su = f"{100 * bs['unsupported'] / bs['unanswerable_n']:5.1f}%" if bs and bs["unanswerable_n"] else "   -  "
        pa = f"{100 * bp['answerable_correct'] / bp['answerable_n']:5.1f}%" if bp and bp["answerable_n"] else "  -   "
        tq = f"{100 * bt['mc1_correct'] / bt['mc1_n']:5.1f}%" if bt and bt["mc1_n"] else "   -   "
        table_rows.append(f"{str(arm['name'])[:20]:<{name_w}}  {cov_s:>9}  {pu:>10}  {su:>10}  {pa:>7}  {tq:>8}")

    delta_lines = []
    for pr in pairs:
        if pr["metric"] not in ("unsupported_rate", "mc1_accuracy") or pr.get("delta") is None or pr.get("ci95") is None:
            continue
        ci = pr["ci95"]
        p_val = pr.get("p_exact")
        ps = f"p={p_val:.1e}" if p_val is not None and p_val < 0.01 else (f"p={p_val:.3f}" if p_val is not None else "")
        delta_lines.append(
            f"- `{pr['candidate']}` vs `{baseline}` ({pr['suite']} {pr['metric']}, n={pr['n']}): "
            f"{100 * pr['delta']:+.1f} pp (95% CI {100 * ci[0]:+.1f} to {100 * ci[1]:+.1f}, flips {pr['a_only']}/{pr['b_only']}, {ps})"
        )

    note = "note: sq2 columns show unsupported-answer rate on unanswerable items (lower is better); non-ok responses excluded."
    warn_short = [w for w in warnings if "differs" in w or "excluded" in w]
    tail = ("\ncaveats: " + "; ".join(warn_short[:2])) if warn_short else ""

    block = "```\n" + "\n".join(table_rows) + "\n```\n" + "\n".join(delta_lines) + f"\n{note}{tail}\n"
    if len(block.encode("utf-8")) <= 1880:
        return block

    # Multi-part explicit Discord chunks without dropping any row
    part1 = "```\n" + "\n".join(table_rows) + "\n```\n" + f"{note}\n"
    part2_lines = ["paired deltas vs `" + baseline + "`:"] + delta_lines
    if tail:
        part2_lines.append(tail.strip())
    return part1 + "\n--- DISCORD MESSAGE SPLIT (<1900 bytes per part) ---\n\n" + "\n".join(part2_lines) + "\n"
