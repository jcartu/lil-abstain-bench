"""OpenAI-compatible streaming inference with explicit failure accounting."""
from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager
import json
import os
from pathlib import Path
import select
import sys
import time
from urllib.parse import urlsplit, urlunsplit

import httpx
from rich.console import Console
from rich.live import Live

from .evidence import (Journal, TERMINAL_STATUSES, atomic_json, case_key, create_run, load_run,
                       make_record, run_lock, utc_now)
from .scoring import SCORER_VERSION, summarize
from .ui import Dashboard


def normalize_base(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Base URL must be an http(s) URL, e.g. http://localhost:8000/v1")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Do not embed credentials, query strings or fragments in the base URL; use an API-key environment variable")
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions") or path.endswith("/models"):
        raise ValueError("Use the API base URL, not the /chat/completions or /models endpoint")
    if not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


class Keys(AbstractContextManager):
    """Small presentation-only keyboard reader; no input thread to leak on exit."""
    def __init__(self, enabled: bool):
        self.enabled = enabled and sys.stdin.isatty()
        self.saved = None

    def __enter__(self):
        if self.enabled and os.name != "nt":
            import termios
            import tty
            self.saved = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        return self

    def read(self) -> str | None:
        if not self.enabled:
            return None
        if os.name == "nt":
            import msvcrt
            return msvcrt.getwch() if msvcrt.kbhit() else None
        if select.select([sys.stdin], [], [], 0)[0]:
            return os.read(sys.stdin.fileno(), 1).decode("utf-8", errors="ignore")
        return None

    def __exit__(self, *exc):
        if self.saved is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.saved)


def new_state(name: str, config: dict, total: int, records: list[dict] | None = None, mode: str = "LIVE") -> dict:
    rows = list(records or [])
    return {"name": name, "model": config.get("model", "unknown"), "base_url": config.get("base_url", "saved evidence"),
            "mode": mode, "started": time.monotonic(), "completed": sum(r["status"] in TERMINAL_STATUSES for r in rows),
            "total": total, "concurrency": config.get("concurrency", 1), "workers": [], "records": rows,
            "events": [], "tokens": 0, "token_samples": [], "status": "running", "warnings": []}


async def identify(client: httpx.AsyncClient, base: str, model: str | None) -> dict:
    response = await client.get(base + "/models")
    if response.status_code == 404 and model:
        return {"id": model, "root": None, "warning": "/models unavailable; model identity not independently advertised"}
    response.raise_for_status()
    models = response.json().get("data", [])
    if model:
        found = next((m for m in models if m.get("id") == model), None)
        if found:
            return found
        raise ValueError(f"Model {model!r} is not advertised; available: {', '.join(m.get('id', '?') for m in models)}")
    if len(models) != 1:
        raise ValueError("Specify --model; endpoint advertises " + ", ".join(m.get("id", "?") for m in models))
    return models[0]


async def sse_events(response: httpx.Response):
    data: list[str] = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield "\n".join(data)


async def infer(client: httpx.AsyncClient, config: dict, case: dict, worker: dict, attempt: int) -> dict:
    started = time.monotonic()
    content: list[str] = []
    reasoning: list[str] = []
    finish = None
    usage: dict = {}
    ttft = None
    record = make_record(case, attempt=attempt)
    payload = {"model": config["model"], "messages": case["messages"], "max_tokens": config["max_tokens"],
               "temperature": config["temperature"], "top_p": config["top_p"], "stream": config["stream"]}
    if config["thinking"] != "default":
        payload["chat_template_kwargs"] = {"enable_thinking": config["thinking"] == "on"}
    if config["stream"]:
        payload["stream_options"] = {"include_usage": True}
    worker.update({"status": "prefill", "suite": case["suite"], "id": case["id"], "content": "", "reasoning": "",
                   "started": started, "ttft": None})
    try:
        if config["stream"]:
            async with client.stream("POST", config["base_url"] + "/chat/completions", json=payload) as response:
                response.raise_for_status()
                async for data in sse_events(response):
                    if data.strip() == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise ValueError("Server returned an error event")
                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    for choice in chunk.get("choices", []):
                        if choice.get("index", 0) != 0:
                            continue
                        delta = choice.get("delta") or {}
                        text = delta.get("content") or ""
                        thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if not isinstance(text, str) or not isinstance(thought, str):
                            raise ValueError("Unsupported non-text completion delta")
                        if text or thought:
                            if ttft is None:
                                ttft = time.monotonic() - started
                            content.append(text)
                            reasoning.append(thought)
                            # Bound display buffers; the durable record retains the complete answer.
                            worker.update({"status": "streaming", "content": (worker["content"] + text)[-12000:],
                                           "reasoning": (worker["reasoning"] + thought)[-12000:], "ttft": ttft})
                        finish = choice.get("finish_reason") or finish
        else:
            response = await client.post(config["base_url"] + "/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
            text, thought = message.get("content") or "", message.get("reasoning_content") or message.get("reasoning") or ""
            if not isinstance(text, str) or not isinstance(thought, str):
                raise ValueError("Unsupported non-text response")
            content.append(text)
            reasoning.append(thought)
            finish = choice.get("finish_reason")
            usage = data.get("usage") or {}
            worker.update({"content": text[-12000:], "reasoning": thought[-12000:]})
        if finish in {"length", "max_tokens"}:
            record["status"] = "truncated"
        elif finish not in {"stop", "eos_token", "end_turn"}:
            record.update(status="error", error="Missing or unsupported finish reason")
        elif not "".join(content).strip():
            record["status"] = "empty"
        else:
            record["status"] = "ok"
    except asyncio.CancelledError:
        record.update(status="cancelled", error="Interrupted; partial response is not scored")
    except httpx.HTTPStatusError as exc:
        record.update(status="error", error=f"HTTP {exc.response.status_code}")
    except httpx.TimeoutException:
        record.update(status="error", error="Request deadline exceeded")
    except httpx.RequestError as exc:
        record.update(status="error", error=type(exc).__name__)
    except (ValueError, KeyError, IndexError, TypeError):
        record.update(status="error", error="Malformed or incomplete completion response")
    record.update(content="".join(content), reasoning="".join(reasoning), finish_reason=finish,
                  seconds=time.monotonic() - started, ttft=ttft, usage=usage)
    worker["status"] = "done" if record["status"] == "ok" else "error"
    return record


async def execute(folder: Path, config: dict, cases: list[dict] | None, datasets: dict | None,
                  name: str | None, console: Console, *, resume: bool = False, plain: bool = False,
                  api_key_env: str = "OPENAI_API_KEY", export_svg: Path | None = None) -> tuple[dict, list[dict]]:
    api_key = os.environ.get(api_key_env, "")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    timeout = httpx.Timeout(config["timeout"], connect=min(15, config["timeout"]))
    async with httpx.AsyncClient(headers=headers, timeout=timeout,
                                 limits=httpx.Limits(max_connections=config["concurrency"] + 2)) as client:
        identity = await identify(client, config["base_url"], config.get("model"))
        config = {**config, "model": identity["id"]}
        if not resume:
            assert cases is not None and datasets is not None
            create_run(folder, name or identity["id"], cases, config, datasets, identity)
        with run_lock(folder):
            metadata, cases, existing = load_run(folder, repair_tail=resume)
            if resume:
                saved_identity = metadata.get("model_info", {})
                for key in ("id", "root"):
                    if saved_identity.get(key) != identity.get(key):
                        raise ValueError(f"Served model {key} changed; create a separate run instead of resuming")
                if saved_identity.get("flare", {}).get("sampling_defaults") != identity.get("flare", {}).get("sampling_defaults"):
                    raise ValueError("Advertised sampling defaults changed since this run")
            state = new_state(metadata["name"], config, len(cases), existing)
            defaults = identity.get("flare", {}).get("sampling_defaults", {})
            ranges = identity.get("flare", {}).get("sampling_ranges", {})
            warnings = list(metadata.get("warnings", []))
            if identity.get("warning"):
                warnings.append(identity["warning"])
            for parameter in ("temperature", "top_p"):
                if parameter in ranges and ranges[parameter] is None and defaults.get(parameter) != config[parameter]:
                    warnings.append(f"Server advertises fixed {parameter}={defaults.get(parameter)}; requested {config[parameter]} is not supported.")
            metadata.update(status="running", warnings=list(dict.fromkeys(warnings)))
            metadata["sessions"].append({"started_at": utc_now(), "model_info": identity})
            state["warnings"] = metadata["warnings"]
            atomic_json(folder / "run.json", metadata)
            done = {case_key(row) for row in existing if row["status"] in TERMINAL_STATUSES}
            attempts = {case_key(row): row["attempt"] for row in existing}
            queue: asyncio.Queue = asyncio.Queue()
            for case in cases:
                if case_key(case) not in done:
                    queue.put_nowait(case)
            # Cancelled rows remain in the journal, but not in the final-response display while retried.
            state["records"] = [row for row in existing if row["status"] in TERMINAL_STATUSES]
            state["tokens"] = sum((row.get("usage", {}).get("completion_tokens") or 0) for row in state["records"])
            state["workers"] = [{"slot": i, "status": "idle", "content": "", "reasoning": ""} for i in range(config["concurrency"])]
            journal = Journal(folder)
            quit_event = asyncio.Event()
            dashboard = Dashboard(console, state)
            interactive = console.is_terminal and not plain
            live = Live(dashboard.render(), console=console, refresh_per_second=8, auto_refresh=False,
                        screen=interactive, transient=False) if interactive else None
            interrupted = False

            async def worker_loop(slot: int):
                worker = state["workers"][slot]
                while not quit_event.is_set():
                    try:
                        case = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        worker["status"] = "idle"
                        return
                    # wait_for bounds total wall time, not merely the gap between streamed chunks.
                    task = asyncio.create_task(infer(client, config, case, worker, attempts.get(case_key(case), 0) + 1))
                    try:
                        record = await asyncio.wait_for(asyncio.shield(task), timeout=config["timeout"])
                    except asyncio.TimeoutError:
                        task.cancel()
                        record = await task
                        record.update(status="error", error="Total request deadline exceeded")
                    except asyncio.CancelledError:
                        task.cancel()
                        record = await task
                    journal.append(record)
                    state["records"].append(record)
                    state["completed"] += record["status"] in TERMINAL_STATUSES
                    usage_tokens = record.get("usage", {}).get("completion_tokens") or 0
                    state["tokens"] += usage_tokens
                    state["events"].append(f"{record['suite']} / {record['id']} · {record['status']} · {record['seconds']:.2f}s")
                    state["events"] = state["events"][-30:]
                    if not interactive:
                        console.print(f"{state['completed']:>5}/{len(cases)}  {case['suite']:<14}  {record['status']:<9}  {record['seconds']:7.2f}s", markup=False)
                    queue.task_done()
                    if record["status"] == "cancelled":
                        return

            async def refresh(keys: Keys):
                last_tokens, last_tick = state["tokens"], time.monotonic()
                while not quit_event.is_set():
                    key = keys.read()
                    if key == "q":
                        quit_event.set()
                        return
                    if key:
                        dashboard.handle_key(key)
                    now = time.monotonic()
                    if now - last_tick >= 1:
                        state["token_samples"].append((state["tokens"] - last_tokens) / (now - last_tick))
                        state["token_samples"] = state["token_samples"][-60:]
                        last_tokens, last_tick = state["tokens"], now
                    if live:
                        live.update(dashboard.render(), refresh=True)
                    await asyncio.sleep(.125)

            tasks: list[asyncio.Task] = []
            painter = stopper = group = None
            try:
                with Keys(interactive) as keys:
                    if live:
                        live.start()
                    tasks = [asyncio.create_task(worker_loop(i)) for i in range(config["concurrency"])]
                    group = asyncio.gather(*tasks)
                    painter = asyncio.create_task(refresh(keys))
                    stopper = asyncio.create_task(quit_event.wait())
                    finished, _ = await asyncio.wait((group, stopper), return_when=asyncio.FIRST_COMPLETED)
                    if group in finished:
                        await group
                    else:
                        interrupted = True
            except (asyncio.CancelledError, KeyboardInterrupt):
                interrupted = True
            finally:
                quit_event.set()
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                for task in (painter, stopper):
                    if task:
                        task.cancel()
                await asyncio.gather(*(t for t in (painter, stopper) if t), return_exceptions=True)
                journal.close()
                state["status"] = "interrupted" if interrupted else "complete"
                if live:
                    # Show final evidence even if display was paused.
                    dashboard.paused = False
                    live.update(dashboard.render(), refresh=True)
                    live.stop()
                if export_svg:
                    export_svg.parent.mkdir(parents=True, exist_ok=True)
                    snapshot = Console(record=True, width=console.width, height=console.height, force_terminal=True,
                                       color_system="truecolor", file=open(os.devnull, "w"))
                    snapshot.print(Dashboard(snapshot, state).render())
                    snapshot.save_svg(str(export_svg), title="ABSTAIN · " + metadata["name"])
                    snapshot.file.close()
                metadata.update(status=state["status"], finished_at=utc_now(), recorded=len(state["records"]))
                atomic_json(folder / "run.json", metadata)
                atomic_json(folder / "summary.json", {"scorer_version": SCORER_VERSION, "suites": summarize(state["records"])})
            return metadata, state["records"]
