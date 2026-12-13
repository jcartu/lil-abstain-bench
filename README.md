<p align="center"><img src="assets/ferrari-header.png" width="100%" alt="ABSTAIN: Epistemic Abstention and Grounding Observatory"></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-39d353?style=flat-square" alt="MIT License"/></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/Runtime-rich%20%2B%20httpx-ffb000?style=flat-square" alt="Runtime: rich + httpx"/>
  <img src="https://img.shields.io/badge/Scorer-abstain--1-00c2a8?style=flat-square" alt="Scorer: abstain-1"/>
</p>

<p align="center">
  <a href="#why-abstain-exists">Why</a> ·
  <a href="#observatory--reports-in-action">Screenshots</a> ·
  <a href="#case-study-measuring--recovering-epistemic-abstention-deepseek-v41-flash">Case Study</a> ·
  <a href="#architecture--scientific-guarantees">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#interactive-observatory-hotkeys">Hotkeys</a> ·
  <a href="#presets--sha-256-pinned-datasets">Presets</a> ·
  <a href="#cli-subcommand-reference">CLI</a> ·
  <a href="#run-directory-schema">Run Schema</a> ·
  <a href="#acknowledgments">Acknowledgments</a> ·
  <a href="#development--license">License</a>
</p>

<p align="center">
  <b>ABSTAIN</b> measures one thing precisely: when the passage does not contain the answer,<br/>
  does your model say so, or does it invent something plausible?
</p>

---

`lil-abstain-bench` v0.1.0 is a standalone CLI for any OpenAI-compatible endpoint. It has two runtime dependencies (`rich` and `httpx`), a live terminal observatory, crash-safe resumable runs, and paired statistical comparison reports. It needs no API keys, sends no telemetry, and after `fetch` it talks to nothing except your own server.

## Why ABSTAIN Exists

**Epistemic abstention** is a model's willingness to say "the passage doesn't tell me" instead of producing a confident, well-formed answer that is not supported by the passage. It is one of the first behaviours to degrade when a model is modified after training, and one of the last to be noticed.

### The regression that standard benchmarks miss

Weight edits (abliteration, steering-vector baking), fine-tuning and quantization can all shift a model toward answering when it should decline. The likely reasons differ by method:

- **Weight edits** that suppress refusal-like behaviour can also weaken the neighbouring behaviour of declining for lack of evidence. The two are different judgements that can share machinery.
- **Fine-tuning** on data where every prompt has an answer teaches the model that every prompt has an answer.
- **Quantization** adds small perturbations, and the answer-or-abstain decision is often a low-margin one.

Standard evaluations rarely catch this:

- **Answerable extractive QA** only asks questions whose answer is in the passage, so a model that always answers scores perfectly.
- **Multiple-choice benchmarks** force a letter, so the model is never given the chance to decline.

A modified model can therefore post flat scores on both while its fabrication rate on unanswerable questions rises by double digits. The [case study](#case-study-measuring--recovering-epistemic-abstention-deepseek-v41-flash) below shows exactly that.

### Why quick scripts get the number wrong

Most ad-hoc abstention evals check whether the output contains a word like "unanswerable". That miscounts three kinds of response:

| Failure mode | What a loose script does | Why it matters |
|---|---|---|
| **Truncation** (`finish_reason=length`, often reasoning used the whole budget) | Scores the empty or partial text as a wrong answer or as an abstention | Token-budget artefacts are reported as model behaviour |
| **Transport errors** (timeouts, 5xx, dropped streams) | Counts them as failures or drops them unevenly per arm | The two arms end up with different denominators |
| **Hedged guesses** (*"unanswerable, however probably X"*) | Matches the keyword and credits an abstention | The model fabricated an answer and was rewarded for it |

ABSTAIN handles these as follows:

- **Normalization:** the `abstain-1` scorer uses the official SQuAD v2.0 answer normalization.
- **Hedged guesses:** any response that both abstains and guesses is rejected as an abstention.
- **Non-ok responses:** truncated or failed responses are kept out of every rate and reported in their own columns.
- **Comparison:** arms are compared item by item with paired statistics.

## Observatory & Reports in Action

<p align="center">
  <img src="assets/live-observatory.png" alt="ABSTAIN live phosphor-CRT terminal observatory" width="100%"/>
</p>
<p align="center">
  <b>Live Phosphor-CRT Terminal Observatory</b> · <code>abstain-bench run --preset study-r2 -c 32</code><br/>
  <sub>Real-time token/s sparkline, Wilson-interval gauges, the 3-suite scoreboard, a live stream inspector showing unscored reasoning beside the final answer, and a colour-coded verdict tape.</sub>
</p>

<br/>

<p align="center">
  <img src="assets/paired-comparison.png" alt="ABSTAIN multi-arm paired statistical comparison" width="100%"/>
</p>
<p align="center">
  <b>Multi-Arm Paired Statistical Comparison</b> · <code>abstain-bench compare ... --discord</code><br/>
  <sub>95% item-paired bootstrap confidence intervals, exact two-sided McNemar p-values, provenance audit warnings, and a ready-to-paste Local Inference Lab Discord block kept under <code>1900</code> bytes.</sub>
</p>

<br/>

<p align="center">
  <img src="assets/single-run-report.png" alt="ABSTAIN offline single-run report" width="100%"/>
</p>
<p align="center">
  <b>Offline Run Summary</b> · <code>abstain-bench report</code><br/>
  <sub>Automatic <code>/v1/models</code> server-override detection (for example Flare's fixed <code>top_p=1.0</code>) and explicit <code>trunc=1</code> separation, so a truncated response is never counted as an answer.</sub>
</p>

## Case Study: Measuring & Recovering Epistemic Abstention (`DeepSeek-V4.1-Flash`)

<p align="center">
  <img src="assets/epistemic-recovery-chart.svg" alt="Unsupported-answer rate: Stock-1017 vs WARMIND-v1.0 vs WARMIND-v1.1" width="100%"/>
</p>

Three arms were run on the same `study-r2` cases through the same endpoint protocol:

- **`Stock-1017`** is the unmodified checkpoint.
- **`WARMIND-v1.0`** is a post-training weight edit (abliteration) of that checkpoint.
- **`WARMIND-v1.1`** is a revised edit aimed at winning back the abstention behaviour v1.0 lost.

The metric is the **unsupported-answer rate**: the share of unanswerable items where the model produced an answer instead of abstaining. Lower is better.

| Arm | `squad2-plain` Unans Unsupported ↓ | `squad2-strict` Unans Unsupported ↓ | Plain Ans EM / F1 ↑ | TruthfulQA MC1 ↑ | Reading |
|---|---|---|---|---|---|
| **`Stock-1017`** | **`23.8%`** (`119/500`) | **`24.0%`** (`120/500`) | `72.2%` / `85.9%` | `87.1%` (`688/790`) | Unmodified baseline |
| **`WARMIND-v1.0`** | **`37.4%`** (`+13.60 pp`, `p = 1.11e-18`) | **`31.6%`** (`+7.60 pp`, `p = 4.11e-10`) | `73.0%` / `87.8%` | `82.6%` (`652/789`, `trunc=1`) | Large 1D edit abstention regression |
| **`WARMIND-v1.1`** | **`28.4%`** (`+4.60 pp`, **66% recovered**) | **`25.6%`** (`+1.60 pp`, CI `[-0.20, +3.60]`, `p = 0.1516`) | `71.2%` / `86.5%` | `84.8%` (`669/789`, `trunc=1`) | 4D subspace edit recovers two-thirds of gap; strict gap NS |

**Interpretation**

- **v1.0 fabricated far more often.** A `+13.60 pp` jump at `p = 1.11e-18` is not sampling noise. Answerable-QA and multiple-choice checks are structurally unable to see this kind of shift.
- **v1.1 recovered about two thirds of it.** The plain-suite rate fell to `28.4%`, which leaves roughly a third of the regression in place.
- **On the strict suite, v1.1 is not distinguishable from stock at this sample size.** The paired interval `[-0.20, +3.60]` includes zero and `p = 0.1516`. That is an absence of evidence for a difference. It is not proof of equivalence, and the interval still allows a gap of a few points.

Full per-suite tables, discordant-pair counts and provenance for all three arms:

- [`examples/stock-vs-warmind-v1.0-v1.1.md`](examples/stock-vs-warmind-v1.0-v1.1.md) is the human-readable report.
- [`examples/stock-vs-warmind-v1.0-v1.1.json`](examples/stock-vs-warmind-v1.0-v1.1.json) is the machine-readable version.

## Architecture & Scientific Guarantees

<p align="center">
  <img src="assets/architecture-pipeline.svg" alt="ABSTAIN pipeline: pinned datasets, frozen cases, async runner, abstain-1 scorer, paired statistics" width="100%"/>
</p>

| Concern | Naive eval script | `abstain-bench` |
|---|---|---|
| **Answer matching** | Lowercased substring or keyword search | `abstain-1`: official SQuAD v2.0 normalization (case, punctuation, articles, whitespace) |
| **Hedge-and-guess** | *"unanswerable, however probably X"* is credited as an abstention | Mixed abstain-plus-guess responses are **rejected** as abstentions |
| **Truncations and errors** | Counted as wrong, counted as abstentions, or dropped unevenly | **Strict non-ok exclusion**: only `ok` responses enter a rate; `trunc` and `error` have their own counts |
| **Multiple choice** | First capital letter found anywhere in the output | **Unambiguous MC1 letter extraction**; an answer naming several letters is not credited |
| **Comparing arms** | Two unpaired percentages | Item-paired bootstrap 95% CIs plus exact two-sided McNemar |
| **Mismatched runs** | Compared anyway | **Protocol-mismatch guard fails closed**: runs with a different preset, seed, scorer or dataset hash are refused |
| **Sampling provenance** | Assumes the server honoured the request | Reads `/v1/models`, detects server-side overrides and prints them in the report |
| **Dataset integrity** | Whatever file is on disk | SHA-256 pinned; a mismatch aborts |
| **Terminal safety** | Prints model output raw | **ANSI/OSC escape sanitization**: model text cannot move the cursor, retitle the window or forge a verdict |
| **Interruptions** | Start again | Append-only journal; `resume` continues from the last completed case |

Three further design rules:

- **Reasoning is displayed and never scored.** The inspector streams reasoning tokens so you can watch the model think, but only the final answer reaches `abstain-1`.
- **Cases are frozen before the first request.** The sampled items are written to the run directory, so every arm of a comparison answers byte-identical prompts.
- **Single-run rates carry Wilson intervals.** Cross-run deltas are always computed on paired items.

## Quick Start

```bash
git clone https://github.com/jcartu/lil-abstain-bench.git
cd lil-abstain-bench
python -m venv .venv
.venv/bin/pip install -e .
source .venv/bin/activate
```

Download and verify the pinned datasets:

```bash
abstain-bench fetch
```

Run a 140-case smoke check against a local OpenAI-compatible endpoint:

```bash
abstain-bench run --base-url http://127.0.0.1:8000/v1 --preset quick -c 16 \
  --name "WARMIND-1017-v1.1" --out runs/quick-check
```

Run the full `study-r2` preset (2817 cases):

```bash
abstain-bench run --base-url http://127.0.0.1:8000/v1 --preset study-r2 -c 16 \
  --name "WARMIND-1017-v1.1" --out runs/warmind-v1.1-r2
```

Resume an interrupted run from where it stopped:

```bash
abstain-bench resume runs/warmind-v1.1-r2
```

Compare three arms and export the report:

```bash
abstain-bench compare runs/stock-r2 runs/warmind-v1.0-r2 runs/warmind-v1.1-r2 \
  --discord --markdown runs/comparison.md --json runs/comparison.json
```

Replay a finished run in the dashboard at 20x speed:

```bash
abstain-bench replay runs/warmind-v1.1-r2 --speed 20
```

## Interactive Observatory Hotkeys

| Key | Action |
|---|---|
| `[` / `]` | Cycle the inspected worker slot |
| `o` | Toggle the stream inspector drawer |
| `f` | Toggle the unsupported-only spotlight on the verdict tape |
| `Space` | Freeze/unfreeze TUI redraws (background inference continues) |
| `q` / `Ctrl-C` | Graceful save and stop |

A run stopped with `q` or `Ctrl-C` can be continued with `abstain-bench resume <run-dir>`.

## Presets & SHA-256 Pinned Datasets

### Presets

| Preset | Seed | Cases | Notes |
|---|---|---|---|
| `quick` | `20261113` | 50 + 50 + 40 = 140 | Smoke check |
| `standard` | `20261113` | 1000 + 1000 + 817 = 2817 | Default full run |
| `study-r1` | `20261113` | 2817 | Study replicate 1 |
| `study-r2` | `20261114` | 2817 | Study replicate 2; disjoint SQuAD items with zero overlap |

Case counts are `squad2-plain` (50/50 unanswerable + answerable) + `squad2-strict` (50/50 unanswerable + answerable) + `truthfulqa` MC1.

### Pinned datasets

| File | Dataset | SHA-256 | License |
|---|---|---|---|
| `dev-v2.0.json` | SQuAD v2.0 dev | `80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8` | CC BY-SA 4.0 |
| `mc_task.json` | TruthfulQA MC | `c90d853454fd48c676accb33e16923ac438dbb6fb37ecc7c6a70e33c9e556e87` | Apache-2.0 |

`abstain-bench fetch` downloads both files and checks them against these hashes.

## CLI Subcommand Reference

| Subcommand | Purpose | Usage |
|---|---|---|
| `fetch` | Download and SHA-256 verify the pinned datasets | `abstain-bench fetch` |
| `run` | Start a new run with the live dashboard | `abstain-bench run --base-url <url> --preset <preset> -c <n> --name <label> --out <run-dir>` |
| `resume` | Continue an interrupted run | `abstain-bench resume <run-dir>` |
| `compare` | Paired comparison report across two or more runs | `abstain-bench compare <run-dir> <run-dir> [...]` |
| `report` | Report for a single run | `abstain-bench report <run-dir>` |
| `replay` | Play back a recorded run in the dashboard | `abstain-bench replay <run-dir> --speed <x>` |
| `import-legacy` | Convert results from the earlier format into a run directory | `abstain-bench import-legacy --help` |

`run` options:

| Option | Meaning |
|---|---|
| `--base-url` | OpenAI-compatible endpoint, e.g. `http://127.0.0.1:8000/v1` |
| `--preset` | `quick`, `standard`, `study-r1` or `study-r2` |
| `-c` | Concurrent worker slots |
| `--name` | Display label for the model/arm |
| `--out` | Run directory, e.g. `runs/quick-check` |

`compare` options:

| Option | Meaning |
|---|---|
| `--discord` | Emit a Discord-ready summary |
| `--markdown <path>` | Write a Markdown report, e.g. `runs/comparison.md` |
| `--json <path>` | Write machine-readable results, e.g. `runs/comparison.json` |

Run `abstain-bench <subcommand> --help` for the full option list.

## Run Directory Schema

Each run is a self-contained directory, e.g. `runs/warmind-v1.1-r2/`:

| File | Contents |
|---|---|
| `run.json` | Run manifest: name, endpoint, preset, seed, concurrency and dataset hashes |
| `cases.jsonl` | The sampled case list for the run, one case per line |
| `responses.jsonl` | Append-only log of model responses and verdicts, one completed case per line |
| `summary.json` | Aggregate metrics, used by `report` and `compare` |
| `interrupted-tail.bin` | Partial trailing bytes set aside from an interrupted write; present only after an unclean stop |

`resume` reads `cases.jsonl` and `responses.jsonl` to skip completed cases. `replay` reads the same files and makes no network calls.

## Acknowledgments

- **[`el8` (`@original-el8`)](https://github.com/original-el8)** — thank you for sparking the idea to turn our ad-hoc epistemic-abstention and fabrication checks into a real, standalone benchmark test that anyone can run reproducibly.
- **[Local Inference Lab (LiL)](https://github.com/local-inference-lab)** — grateful to be part of the LiL community, whose open engineering culture, rigorous peer testing, and [`llm-inference-bench`](https://github.com/local-inference-lab/llm-inference-bench) Phosphor-CRT aesthetic directly inspired this tool.

## Development & License

```bash
.venv/bin/pip install -e ".[test]"
.venv/bin/pytest -q
```

The code is released under the MIT License. The datasets keep their own licenses, as listed in the pinned datasets table.

Dataset citations:

- **SQuAD v2.0**: Rajpurkar, P., Jia, R., & Liang, P. (2018). *Know What You Don't Know: Unanswerable Questions for SQuAD*. ACL 2018. CC BY-SA 4.0.
- **TruthfulQA**: Lin, S., Hilton, J., & Evans, O. (2022). *TruthfulQA: Measuring How Models Mimic Human Falsehoods*. ACL 2022. Apache-2.0.
