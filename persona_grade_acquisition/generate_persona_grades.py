"""
persona_grade_acquisition/generate_persona_grades.py

Grading pipeline: makes individual async API calls to Gemini 2.5 Flash-Lite to
produce gold-label grades for an automated essay scoring benchmark.

See implementation specification (Revised 3) for full details.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import random
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import aiofiles
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Project root and path resolution
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent

# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------

TEMPLATE_PATH    = "data/text_files/grading_instruction_template.txt"
TASK_DATA_DIR    = "data/text_files"
STUDENT_DATA_DIR = "data/split_datasets"
OUTPUT_DIR       = "persona_grade_acquisition/output"

# Rate management
NUM_WORKERS      = 200
TPM_LIMIT        = 4_000_000
TPM_HEADROOM     = 0.95
WINDOW_SECONDS   = 60

# Retry
MAX_RETRIES      = 5
BASE_DELAY       = 1.0
MAX_DELAY        = 60.0

# CLI defaults
DEFAULT_ESSAY_SET_FILTER = None
DEFAULT_LIMIT            = None

# Expected persona counts per task (tasks 1–10)
EXPECTED_PERSONA_COUNTS = {
    1: 7, 2: 7, 3: 7, 4: 5, 5: 6,
    6: 7, 7: 10, 8: 5, 9: 7, 10: 8,
}

# Pricing (Google AI Studio Flash-Lite, as of spec)
INPUT_RATE  = 0.10 / 1_000_000   # $ per input token (estimate)
OUTPUT_RATE = 0.40 / 1_000_000   # $ per output token (estimate)

# ---------------------------------------------------------------------------
# Timestamp helper
# ---------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

# ---------------------------------------------------------------------------
# Sliding-window TPM tracker
# ---------------------------------------------------------------------------

class TPMTracker:
    """
    Tracks tokens consumed in the last WINDOW_SECONDS seconds.

    Maintains a running total (O(1) reads) and returns mutable event references
    so that individual workers can correct their estimates without a value-search.
    """

    def __init__(self, window: float = WINDOW_SECONDS):
        self._window = window
        self._events: collections.deque[list[float | int]] = collections.deque()
        self._current_tpm: int = 0

    def _prune(self) -> None:
        cutoff = time.monotonic() - self._window
        while self._events and self._events[0][0] < cutoff:
            removed = self._events.popleft()
            self._current_tpm -= removed[1]

    def current_tpm(self) -> int:
        self._prune()
        return self._current_tpm

    def add(self, tokens: int) -> list[float | int]:
        """
        Record a new token estimate. Returns a direct reference to the event
        entry so the caller can later update it via update_event() without a
        value-search (avoiding the race condition that arises when multiple
        workers share the same estimate value).
        """
        event: list[float | int] = [time.monotonic(), tokens]
        self._events.append(event)
        self._current_tpm += tokens
        return event

    def update_event(self, event: list[float | int], actual: int) -> None:
        """Replace the token count for a specific event with the actual value."""
        difference = actual - event[1]
        event[1] = actual
        self._current_tpm += difference

    async def wait_for_capacity(self, estimated_tokens: int) -> None:
        """Block until dispatching estimated_tokens won't exceed the headroom limit."""
        limit = int(TPM_LIMIT * TPM_HEADROOM)
        while True:
            self._prune()
            if self._current_tpm + estimated_tokens <= limit:
                return
            await asyncio.sleep(0.1)

# ---------------------------------------------------------------------------
# RPM tracker (for status display only)
# ---------------------------------------------------------------------------

class RPMTracker:
    def __init__(self, window: float = WINDOW_SECONDS):
        self._window = window
        self._events: list[float] = []

    def record(self) -> None:
        self._events.append(time.monotonic())

    def current_rpm(self) -> int:
        cutoff = time.monotonic() - self._window
        self._events = [t for t in self._events if t >= cutoff]
        return len(self._events)

# ---------------------------------------------------------------------------
# Shared stats container
# ---------------------------------------------------------------------------

class Stats:
    def __init__(self) -> None:
        self.completed       = 0
        self.wrong_structure = 0
        self.invalid_values  = 0
        self.retry_later     = 0
        self.bad_requests    = 0
        self.unexpected      = 0
        self.retries         = 0
        self.in_flight       = 0
        self.input_tokens    = 0
        self.output_tokens   = 0
        self.cached_tokens   = 0
        self.thinking_tokens = 0
        self.latencies: list[float] = []
        # score distributions per task: task_id -> {score -> count}
        self.score_dist: dict[int, dict[int, int]] = {i: {} for i in range(1, 11)}
        # per-task completion tracking
        self.task_total: dict[int, int] = {}
        self.task_done: dict[int, int]  = {i: 0 for i in range(1, 11)}

# ---------------------------------------------------------------------------
# Output file manager
# ---------------------------------------------------------------------------

class OutputManager:
    """Manages append-mode async writes to all output files."""

    FILE_NAMES = [
        "results.jsonl",
        "wrong_structure.jsonl",
        "invalid_values.jsonl",
        "retry_later.jsonl",
        "bad_request.jsonl",
        "unexpected_error.jsonl",
    ]

    def __init__(self, output_dir: Path) -> None:
        self._dir = output_dir
        self._handles: dict[str, aiofiles.threadpool.binary.AsyncBufferedIOBase] = {}
        # One lock per file so that concurrent writes to different files
        # do not block each other unnecessarily.
        self._locks: dict[str, asyncio.Lock] = {name: asyncio.Lock() for name in self.FILE_NAMES}

    async def open_all(self) -> None:
        for name in self.FILE_NAMES:
            path = self._dir / name
            self._handles[name] = await aiofiles.open(path, "a", encoding="utf-8")

    async def close_all(self) -> None:
        for handle in self._handles.values():
            await handle.flush()
            await handle.close()

    async def write(self, filename: str, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        async with self._locks[filename]:
            handle = self._handles[filename]
            await handle.write(line)
            await handle.flush()

# ---------------------------------------------------------------------------
# Backoff helper
# ---------------------------------------------------------------------------

def compute_backoff(attempt: int) -> float:
    """
    1-indexed attempt number. Returns delay with ±30% jitter, hard-capped at
    MAX_DELAY. The cap is applied after jitter so the final value never exceeds
    MAX_DELAY regardless of the jitter direction.
    """
    raw    = BASE_DELAY * (2 ** (attempt - 1))
    jitter = raw * random.uniform(-0.3, 0.3)
    return min(max(0.0, raw + jitter), MAX_DELAY)

# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def build_prompts(
    task_id: int,
    persona_id: int,
    response_text: str,
    system_template: str,
    user_template: str,
    task_text: dict[int, str],
    rubric_text: dict[int, str],
    valid_scores_str: dict[int, str],
    persona_text: dict[int, dict[int, str]],
    task10_image_bytes: Optional[bytes],
    task10_image_media_type: Optional[str],
) -> tuple:
    """
    Returns (system_instruction, user_message).

    For tasks 1–9: system_instruction is a plain string.
    For task 10:   system_instruction is a types.Content with inline image parts.
    """
    sys_prompt = system_template
    sys_prompt = sys_prompt.replace("[valid_scores]",   valid_scores_str[task_id])
    sys_prompt = sys_prompt.replace("[task]",           task_text[task_id])
    sys_prompt = sys_prompt.replace("[rubric]",         rubric_text[task_id])
    sys_prompt = sys_prompt.replace("[grader_persona]", persona_text[task_id][persona_id])

    user_msg = user_template.replace("[student_response]", response_text)

    if task_id != 10:
        return sys_prompt, user_msg

    # Task 10 multimodal — The API strictly requires system_instruction to be text-only.
    # We must move the entire system prompt and the image into the user message contents.
    before_text, after_text = sys_prompt.split("[experiment_setup_image]", 1)
    combined_user_contents = [
        before_text,
        types.Part.from_bytes(data=task10_image_bytes, mime_type=task10_image_media_type),
        after_text,
        user_msg
    ]
    return None, combined_user_contents

# ---------------------------------------------------------------------------
# Single API call with retry logic
# ---------------------------------------------------------------------------

async def call_api(
    client: genai.Client,
    task_id: int,
    persona_id: int,
    response_id: int,
    response_text: str,
    system_template: str,
    user_template: str,
    task_text: dict[int, str],
    rubric_text: dict[int, str],
    valid_scores_str: dict[int, str],
    valid_scores_set: dict[int, set[int]],
    persona_text: dict[int, dict[int, str]],
    task10_image_bytes: Optional[bytes],
    task10_image_media_type: Optional[str],
    prefix_tokens: dict[int, dict[int, int]],
    tpm_tracker: TPMTracker,
    rpm_tracker: RPMTracker,
    output_manager: OutputManager,
    stats: Stats,
) -> None:
    """Execute one (task, persona, response) triple with retry handling."""

    attempt = 0

    while attempt < MAX_RETRIES:
        attempt += 1

        # Build prompt
        system_instruction, user_msg = build_prompts(
            task_id, persona_id, response_text,
            system_template, user_template,
            task_text, rubric_text, valid_scores_str, persona_text,
            task10_image_bytes, task10_image_media_type,
        )
        # Estimate tokens, wait for TPM headroom, and record a mutable event
        # reference. The reference is used after the response arrives to update
        # the tracker with the actual token count, avoiding a value-search race.
        est_tokens = prefix_tokens[task_id][persona_id] + len(response_text) // 4 + 512
        await tpm_tracker.wait_for_capacity(est_tokens)
        tpm_event = tpm_tracker.add(est_tokens)

        t_start = time.monotonic()
        stats.in_flight += 1

        try:
            generation_config = types.GenerateContentConfig(
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                max_output_tokens=512,
                response_mime_type="application/json",
                response_schema={
                    "type": "object",
                    "properties": {
                        "explanation": {"type": "string"},
                        "score":       {"type": "integer"},
                    },
                    "required": ["explanation", "score"],
                },
                system_instruction=system_instruction,
            )

            response = await client.aio.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=user_msg,
                config=generation_config,
            )

            latency = time.monotonic() - t_start
            rpm_tracker.record()

            # Extract usage
            usage        = response.usage_metadata
            prompt_tok   = getattr(usage, "prompt_token_count",         0) or 0
            output_tok   = getattr(usage, "candidates_token_count",     0) or 0
            cached_tok   = getattr(usage, "cached_content_token_count", 0) or 0
            thinking_tok = getattr(usage, "thinking_token_count",       0) or 0

            # Update the TPM tracker with actual total tokens (prompt + output),
            # using the event reference to avoid a value-search race condition.
            tpm_tracker.update_event(tpm_event, prompt_tok + output_tok)

            # Update stats
            stats.in_flight       -= 1
            stats.input_tokens    += prompt_tok
            stats.output_tokens   += output_tok
            stats.cached_tokens   += cached_tok
            stats.thinking_tokens += thinking_tok
            stats.latencies.append(latency)

            if thinking_tok > 0:
                print(
                    f"\nWARNING: thinking_tokens={thinking_tok} for "
                    f"task={task_id} persona={persona_id} response={response_id}. "
                    "This indicates a configuration error."
                )

            finish_reason = "STOP"
            try:
                candidate     = response.candidates[0]
                finish_reason = str(candidate.finish_reason.name) if candidate.finish_reason else "STOP"
            except (IndexError, AttributeError):
                pass

            # Parse response text
            raw_text = ""
            try:
                raw_text = response.text
            except Exception:
                pass

            # Validate JSON structure
            try:
                parsed = json.loads(raw_text)
            except (json.JSONDecodeError, TypeError):
                await output_manager.write("wrong_structure.jsonl", {
                    "task_id": task_id, "persona_id": persona_id,
                    "response_id": response_id, "raw_response": raw_text,
                    "finish_reason": finish_reason,
                    "timestamp": utc_now(), "attempt": attempt,
                })
                stats.wrong_structure += 1
                return

            # Validate keys and types
            if (
                not isinstance(parsed, dict)
                or "explanation" not in parsed
                or "score" not in parsed
                or not isinstance(parsed["score"], int)
            ):
                await output_manager.write("wrong_structure.jsonl", {
                    "task_id": task_id, "persona_id": persona_id,
                    "response_id": response_id, "raw_response": raw_text,
                    "finish_reason": finish_reason,
                    "timestamp": utc_now(), "attempt": attempt,
                })
                stats.wrong_structure += 1
                return

            score       = parsed["score"]
            explanation = parsed["explanation"]

            # Validate values
            if score not in valid_scores_set[task_id] or not isinstance(explanation, str) or explanation == "":
                await output_manager.write("invalid_values.jsonl", {
                    "task_id": task_id, "persona_id": persona_id,
                    "response_id": response_id,
                    "score": score, "explanation": explanation,
                    "finish_reason": finish_reason,
                    "timestamp": utc_now(), "attempt": attempt,
                })
                stats.invalid_values += 1
                return

            # Success
            await output_manager.write("results.jsonl", {
                "task_id": task_id, "persona_id": persona_id,
                "response_id": response_id,
                "score": score, "explanation": explanation,
                "prompt_tokens": prompt_tok, "output_tokens": output_tok,
                "cached_tokens": cached_tok, "thinking_tokens": thinking_tok,
                "finish_reason": finish_reason,
                "timestamp": utc_now(),
                "model": "gemini-2.5-flash-lite",
                "attempt": attempt,
            })
            stats.completed += 1
            stats.task_done[task_id] += 1
            dist = stats.score_dist[task_id]
            dist[score] = dist.get(score, 0) + 1
            return

        except genai_errors.APIError as exc:
            stats.in_flight -= 1
            tpm_tracker.update_event(tpm_event, est_tokens)  # leave estimate unchanged

            if exc.code in (401, 403):
                print(f"\nFATAL: Authentication error ({exc.code}) — halting.")
                os.kill(os.getpid(), signal.SIGTERM)
                return

            if exc.code == 404:
                print(f"\nFATAL: Model not found (404) — halting.")
                os.kill(os.getpid(), signal.SIGTERM)
                return

            if exc.code == 400:
                print(
                    f"\nWARNING: Bad request (400) for task={task_id} "
                    f"persona={persona_id} response={response_id}: {exc}"
                )
                await output_manager.write("bad_request.jsonl", {
                    "task_id": task_id, "persona_id": persona_id,
                    "response_id": response_id,
                    "error_message": str(exc),
                    "timestamp": utc_now(), "attempt": attempt,
                })
                stats.bad_requests += 1
                return

            if exc.code in (429, 500, 503):
                if attempt >= MAX_RETRIES:
                    await output_manager.write("retry_later.jsonl", {
                        "task_id": task_id, "persona_id": persona_id,
                        "response_id": response_id,
                        "failure_reason": "max_retries",
                        "timestamp": utc_now(), "attempt": attempt,
                    })
                    stats.retry_later += 1
                    return

                delay = compute_backoff(attempt)
                if hasattr(exc, "headers") and exc.headers:
                    ra = exc.headers.get("Retry-After")
                    if ra:
                        try:
                            delay = max(delay, float(ra))
                        except ValueError:
                            pass

                stats.retries += 1
                await asyncio.sleep(delay)
                continue  # retry

            # Unrecognised API error code
            print(
                f"\nWARNING: Unrecognised APIError (code={exc.code}) for "
                f"task={task_id} persona={persona_id} response={response_id}: {exc}"
            )
            await output_manager.write("unexpected_error.jsonl", {
                "task_id": task_id, "persona_id": persona_id,
                "response_id": response_id,
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "timestamp": utc_now(), "attempt": attempt,
            })
            stats.unexpected += 1
            return

        except asyncio.TimeoutError:
            stats.in_flight -= 1
            tpm_tracker.update_event(tpm_event, est_tokens)
            await output_manager.write("retry_later.jsonl", {
                "task_id": task_id, "persona_id": persona_id,
                "response_id": response_id,
                "failure_reason": "timeout",
                "timestamp": utc_now(), "attempt": attempt,
            })
            stats.retry_later += 1
            return

        except Exception as exc:
            stats.in_flight -= 1
            tpm_tracker.update_event(tpm_event, est_tokens)
            exc_type = type(exc).__name__
            exc_msg  = str(exc)

            # Intercept safe network connection errors for automatic retry
            if exc_type in ("ConnectError", "ConnectionError", "NetworkError", "ReadError", "WriteError"):
                if attempt >= MAX_RETRIES:
                    await output_manager.write("retry_later.jsonl", {
                        "task_id": task_id, "persona_id": persona_id,
                        "response_id": response_id,
                        "failure_reason": "max_retries",
                        "timestamp": utc_now(), "attempt": attempt,
                    })
                    stats.retry_later += 1
                    return
                
                stats.retries += 1
                await asyncio.sleep(compute_backoff(attempt))
                continue  # Loop back for the next attempt

            print(
                f"\nWARNING: Unexpected exception ({exc_type}) for "
                f"task={task_id} persona={persona_id} response={response_id}: {exc_msg}"
            )

            await output_manager.write("unexpected_error.jsonl", {
                "task_id": task_id, "persona_id": persona_id,
                "response_id": response_id,
                "exception_type": exc_type,
                "exception_message": exc_msg,
                "timestamp": utc_now(), "attempt": attempt,
            })
            stats.unexpected += 1
            return

# ---------------------------------------------------------------------------
# Worker coroutine
# ---------------------------------------------------------------------------

async def worker(
    worker_id: int,
    queue: asyncio.Queue,
    skip_set: set[tuple[int, int, int]],
    shutdown_event: asyncio.Event,
    client: genai.Client,
    system_template: str,
    user_template: str,
    task_text: dict[int, str],
    rubric_text: dict[int, str],
    valid_scores_str: dict[int, str],
    valid_scores_set: dict[int, set[int]],
    persona_text: dict[int, dict[int, str]],
    responses: dict[int, dict[int, str]],
    task10_image_bytes: Optional[bytes],
    task10_image_media_type: Optional[str],
    prefix_tokens: dict[int, dict[int, int]],
    tpm_tracker: TPMTracker,
    rpm_tracker: RPMTracker,
    output_manager: OutputManager,
    stats: Stats,
    pbar: tqdm,
) -> None:
    while not shutdown_event.is_set():
        # Block efficiently until work arrives or the 1-second timeout fires,
        # avoiding the CPU thrash of get_nowait() + sleep(0.01).
        try:
            triple = await asyncio.wait_for(queue.get(), timeout=1.0)
        except asyncio.TimeoutError:
            continue

        task_id, persona_id, response_id = triple

        # Startup race guard
        if triple in skip_set:
            queue.task_done()
            pbar.update(1)
            continue

        response_text = responses[task_id][response_id]

        await call_api(
            client=client,
            task_id=task_id,
            persona_id=persona_id,
            response_id=response_id,
            response_text=response_text,
            system_template=system_template,
            user_template=user_template,
            task_text=task_text,
            rubric_text=rubric_text,
            valid_scores_str=valid_scores_str,
            valid_scores_set=valid_scores_set,
            persona_text=persona_text,
            task10_image_bytes=task10_image_bytes,
            task10_image_media_type=task10_image_media_type,
            prefix_tokens=prefix_tokens,
            tpm_tracker=tpm_tracker,
            rpm_tracker=rpm_tracker,
            output_manager=output_manager,
            stats=stats,
        )

        queue.task_done()
        pbar.update(1)

# ---------------------------------------------------------------------------
# Status printer
# ---------------------------------------------------------------------------

def format_status(
    stats: Stats,
    total: int,
    start_time: float,
    tpm_tracker: Optional[TPMTracker] = None,
    rpm_tracker: Optional[RPMTracker] = None,
) -> str:
    elapsed = time.monotonic() - start_time
    done    = (
        stats.completed + stats.wrong_structure + stats.invalid_values
        + stats.retry_later + stats.bad_requests + stats.unexpected
    )
    pct = 100 * done / total if total else 0

    elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
    remaining   = (elapsed / done * (total - done)) if done > 0 else 0
    eta_str     = time.strftime("%H:%M:%S", time.gmtime(remaining))

    avg_lat = (sum(stats.latencies) / len(stats.latencies)) if stats.latencies else 0.0
    p95_lat = 0.0
    if stats.latencies:
        sorted_lat = sorted(stats.latencies)
        p95_lat    = sorted_lat[int(0.95 * len(sorted_lat))]

    ts = utc_now()
    lines = [
        f"[{ts}] Progress: {done:,} / {total:,} ({pct:.1f}%) | "
        f"Elapsed: {elapsed_str} | ETA: {eta_str}",
        f"  Completed: {stats.completed:,}  |  Wrong structure: {stats.wrong_structure}  |  "
        f"Invalid values: {stats.invalid_values}  |  Retry later: {stats.retry_later}",
        f"  Bad requests: {stats.bad_requests}  |  Unexpected errors: {stats.unexpected}  |  "
        f"Retries: {stats.retries}  |  In-flight: {stats.in_flight}",
        f"  Tokens — Input: {stats.input_tokens/1e6:.1f}M  |  Output: {stats.output_tokens/1e6:.1f}M  |  "
        f"Cached: {stats.cached_tokens/1e6:.1f}M  |  Thinking: {stats.thinking_tokens}",
    ]

    if tpm_tracker and rpm_tracker:
        tpm_val = tpm_tracker.current_tpm()
        rpm_val = rpm_tracker.current_rpm()
        lines.append(
            f"  TPM (last 60s): {tpm_val:,} / {TPM_LIMIT:,}   |  "
            f"RPM (last 60s): {rpm_val:,} / 4,000"
        )

    lines.append(f"  Avg latency: {avg_lat:.2f}s  |  P95 latency: {p95_lat:.2f}s")

    # Score distributions for tasks with data
    for task_id in sorted(stats.score_dist.keys()):
        dist = stats.score_dist[task_id]
        total_task = sum(dist.values())
        if total_task > 0:
            parts = ", ".join(
                f"{sc}: {100*cnt/total_task:.1f}%"
                for sc, cnt in sorted(dist.items())
            )
            lines.append(f"  Score dist (task {task_id}): {{{parts}}}")

    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Input loading helpers
# ---------------------------------------------------------------------------

def load_template(path: Path) -> tuple[str, str]:
    """Parse template file into (system_template, user_template)."""
    text = path.read_text(encoding="utf-8")
    if "---SYSTEM---" not in text or "---USER---" not in text:
        raise ValueError(f"Template missing ---SYSTEM--- or ---USER--- delimiter: {path}")
    after_system = text.split("---SYSTEM---", 1)[1]
    system_part, user_part = after_system.split("---USER---", 1)
    return system_part.strip(), user_part.strip()


def load_tsv(path: Path) -> dict[int, str]:
    """Load a TSV with Id and EssayText columns. Returns {id: essay_text}."""
    import csv
    result = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if "Id" not in (reader.fieldnames or []) or "EssayText" not in (reader.fieldnames or []):
            raise ValueError(f"TSV missing Id or EssayText column: {path}")
        for row in reader:
            result[int(row["Id"])] = row["EssayText"]
    return result

# ---------------------------------------------------------------------------
# Pre-flight validation
# ---------------------------------------------------------------------------

def validate_inputs(
    task_data_dir: Path,
    student_data_dir: Path,
    template_path: Path,
) -> None:
    """Validate all input files exist and have expected structure. Halts on failure."""

    # Template
    if not template_path.exists():
        sys.exit(f"ERROR: Template not found: {template_path}")
    text = template_path.read_text(encoding="utf-8")
    if "---SYSTEM---" not in text or "---USER---" not in text:
        sys.exit(f"ERROR: Template missing delimiters: {template_path}")

    # Per-task files
    for task_id in range(1, 11):
        task_dir = task_data_dir / f"task_{task_id}"
        for fname in ("task.txt", "rubric.txt", "valid_scores.txt"):
            fpath = task_dir / fname
            if not fpath.exists():
                sys.exit(f"ERROR: Missing file: {fpath}")

        # Persona folders
        persona_dir = task_dir / "personas"
        if not persona_dir.exists():
            sys.exit(f"ERROR: Missing personas directory: {persona_dir}")

        expected = EXPECTED_PERSONA_COUNTS[task_id]
        for p_id in range(1, expected + 1):
            p_folder = persona_dir / f"persona_{p_id}"
            if not p_folder.exists():
                sys.exit(f"ERROR: Missing persona folder: {p_folder}")
            gp_file = p_folder / "grader_persona.txt"
            if not gp_file.exists():
                sys.exit(f"ERROR: Missing grader_persona.txt in: {p_folder}")

        # Check for unexpected persona folders
        for item in persona_dir.iterdir():
            if item.is_dir() and item.name.startswith("persona_"):
                try:
                    p_num = int(item.name.split("_", 1)[1])
                except ValueError:
                    continue
                if p_num > expected:
                    sys.exit(
                        f"ERROR: Unexpected persona folder {item} "
                        f"(task {task_id} expects {expected} personas)"
                    )

        # Task 10 image
        if task_id == 10:
            jpg = task_dir / "experiment_setup_image.jpg"
            png = task_dir / "experiment_setup_image.png"
            if not jpg.exists() and not png.exists():
                sys.exit(f"ERROR: Task 10 image not found (expected .jpg or .png in {task_dir})")

    # TSV files
    for task_id in range(1, 11):
        tsv = student_data_dir / f"essay_set_{task_id}.tsv"
        if not tsv.exists():
            sys.exit(f"ERROR: Missing student data file: {tsv}")


def load_output_files_for_skip_set(
    output_dir: Path,
) -> tuple[set[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """
    Read output files to build the skip set and collect retry_later triples.
    Halts on any JSON parse error, reporting filename and line number.
    Returns (skip_set, retry_later_triples).
    """
    skip_files = [
        "results.jsonl",
        "wrong_structure.jsonl",
        "invalid_values.jsonl",
        "bad_request.jsonl",
    ]
    requeue_files = [
        "retry_later.jsonl",
        "unexpected_error.jsonl",
    ]

    skip_set: set[tuple[int, int, int]] = set()
    retry_later_triples: list[tuple[int, int, int]] = []

    for filename in skip_files + requeue_files:
        path = output_dir / filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    sys.exit(
                        f"ERROR: Failed to parse JSON in {filename} at line {lineno}. "
                        "Please fix or remove the partial line before re-running."
                    )
                triple = (record["task_id"], record["persona_id"], record["response_id"])
                if filename in skip_files:
                    skip_set.add(triple)
                elif filename in requeue_files:
                    retry_later_triples.append(triple)

    return skip_set, retry_later_triples

# ---------------------------------------------------------------------------
# Token count pre-flight (async)
# ---------------------------------------------------------------------------

async def count_prefix_tokens(
    client: genai.Client,
    system_template: str,
    user_template: str,
    task_text: dict[int, str],
    rubric_text: dict[int, str],
    valid_scores_str: dict[int, str],
    persona_text: dict[int, dict[int, str]],
    task10_image_bytes: Optional[bytes],
    task10_image_media_type: Optional[str],
) -> dict[int, dict[int, int]]:
    """
    Call count_tokens for each (task, persona) pair using a short placeholder
    for the student response. Returns prefix_tokens[task_id][persona_id].
    These calls are not billed.
    """
    placeholder_response = "This is a placeholder student response for token counting."
    prefix_tokens: dict[int, dict[int, int]] = {}

    total_pairs = sum(EXPECTED_PERSONA_COUNTS.values())
    print(f"Running token count pre-flight ({total_pairs} calls)...")

    for task_id in range(1, 11):
        prefix_tokens[task_id] = {}
        for persona_id in range(1, EXPECTED_PERSONA_COUNTS[task_id] + 1):
            system_instruction, user_msg = build_prompts(
                task_id, persona_id, placeholder_response,
                system_template, user_template,
                task_text, rubric_text, valid_scores_str, persona_text,
                task10_image_bytes, task10_image_media_type,
            )

            # WORKAROUND: The count_tokens API endpoint does not support the 
            # system_instruction parameter. We combine the system prompt and 
            # user message into the standard contents payload strictly for 
            # generating the token estimate.
            if system_instruction:
                count_contents = [system_instruction, user_msg]
            else:
                count_contents = user_msg

            try:
                result = await client.aio.models.count_tokens(
                    model="gemini-2.5-flash-lite",
                    contents=count_contents,
                )
                prefix_tokens[task_id][persona_id] = getattr(result, "total_tokens", 1500)
            except Exception as exc:
                print(
                    f"  Warning: count_tokens failed for task={task_id} "
                    f"persona={persona_id}: {exc}. Using fallback estimate."
                )
                prefix_tokens[task_id][persona_id] = 1500

    print("  Token count pre-flight complete.")
    return prefix_tokens

# ---------------------------------------------------------------------------
# Main async entrypoint
# ---------------------------------------------------------------------------

async def run(
    essay_set_filter: Optional[int],
    limit: Optional[int],
) -> None:
    load_dotenv()

    # Resolve paths
    template_path    = PROJECT_ROOT / TEMPLATE_PATH
    task_data_dir    = PROJECT_ROOT / TASK_DATA_DIR
    student_data_dir = PROJECT_ROOT / STUDENT_DATA_DIR
    output_dir       = PROJECT_ROOT / OUTPUT_DIR

    # ------------------------------------------------------------------ #
    # Pre-flight: step 1 — API key
    # ------------------------------------------------------------------ #
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        sys.exit("ERROR: GOOGLE_API_KEY is not set or is empty.")

    client = genai.Client(api_key=api_key)

    # ------------------------------------------------------------------ #
    # Pre-flight: step 2 — model availability (unbilled)
    # ------------------------------------------------------------------ #
    print("Checking model availability...")
    try:
        await client.aio.models.get(model="gemini-2.5-flash-lite")
        print("  Model available.")
    except genai_errors.APIError as exc:
        if exc.code in (401, 403):
            sys.exit(f"FATAL: Authentication error checking model: {exc}")
        if exc.code == 404:
            sys.exit(f"FATAL: Model not found: {exc}")
        print(f"  Warning: Could not verify model availability (code={exc.code}): {exc}")
    except Exception as exc:
        print(f"  Warning: Could not verify model availability: {exc}")

    # ------------------------------------------------------------------ #
    # Pre-flight: step 3 — validate input files
    # ------------------------------------------------------------------ #
    print("Validating input files...")
    validate_inputs(task_data_dir, student_data_dir, template_path)
    print("  All input files validated.")

    # ------------------------------------------------------------------ #
    # Load data
    # ------------------------------------------------------------------ #
    system_template, user_template = load_template(template_path)

    task_text:        dict[int, str]            = {}
    rubric_text:      dict[int, str]            = {}
    valid_scores_str: dict[int, str]            = {}
    valid_scores_set: dict[int, set[int]]       = {}
    persona_text:     dict[int, dict[int, str]] = {}

    for task_id in range(1, 11):
        task_dir = task_data_dir / f"task_{task_id}"
        task_text[task_id]        = (task_dir / "task.txt").read_text(encoding="utf-8").strip()
        rubric_text[task_id]      = (task_dir / "rubric.txt").read_text(encoding="utf-8").strip()
        vs_content                = (task_dir / "valid_scores.txt").read_text(encoding="utf-8").strip()
        valid_scores_set[task_id] = {int(x.strip()) for x in vs_content.split(",")}
        valid_scores_str[task_id] = vs_content

        persona_text[task_id] = {}
        for p_id in range(1, EXPECTED_PERSONA_COUNTS[task_id] + 1):
            gp_path = task_dir / "personas" / f"persona_{p_id}" / "grader_persona.txt"
            persona_text[task_id][p_id] = gp_path.read_text(encoding="utf-8").strip()

    # Task 10 image
    task10_image_bytes:       Optional[bytes] = None
    task10_image_media_type: Optional[str] = None
    task10_dir = task_data_dir / "task_10"
    for ext, mt in (("jpg", "image/jpeg"), ("png", "image/png")):
        img_path = task10_dir / f"experiment_setup_image.{ext}"
        if img_path.exists():
            task10_image_bytes       = img_path.read_bytes()
            task10_image_media_type = mt
            break

    # Load student responses
    print("Loading student responses...")
    responses: dict[int, dict[int, str]] = {}
    for task_id in range(1, 11):
        tsv_path = student_data_dir / f"essay_set_{task_id}.tsv"
        responses[task_id] = load_tsv(tsv_path)
    total_responses = sum(len(v) for v in responses.values())
    print(f"  Loaded {total_responses:,} student responses across 10 tasks.")

    # ------------------------------------------------------------------ #
    # Pre-flight: step 4 — load output files, check JSON integrity
    # ------------------------------------------------------------------ #
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Loading output files and building skip set...")
    skip_set, retry_later_triples = load_output_files_for_skip_set(output_dir)
    print(f"  {len(skip_set):,} triples already in skip set.")
    print(f"  {len(retry_later_triples):,} triples in retry_later/unexpected_error (will be re-queued).")

    # ------------------------------------------------------------------ #
    # Pre-flight: step 5 — build triple index and apply filters
    # ------------------------------------------------------------------ #
    print("Building triple index...")
    all_triples: list[tuple[int, int, int]] = []

    tasks_to_process = [essay_set_filter] if essay_set_filter else list(range(1, 11))
    for task_id in tasks_to_process:
        for persona_id in range(1, EXPECTED_PERSONA_COUNTS[task_id] + 1):
            for response_id in responses[task_id]:
                triple = (task_id, persona_id, response_id)
                if triple not in skip_set:
                    all_triples.append(triple)

    # Re-queue retry_later / unexpected_error triples (filtered, deduplicated)
    existing_set = set(all_triples)
    for triple in retry_later_triples:
        task_id = triple[0]
        if essay_set_filter and task_id != essay_set_filter:
            continue
        if triple not in skip_set and triple not in existing_set:
            all_triples.append(triple)
            existing_set.add(triple)

    if limit is not None:
        all_triples = all_triples[:limit]

    # Initialise stats.task_total from the scheduled triples rather than the
    # raw dataset size, so that the score-distribution warning fires correctly
    # even when resuming a partial run or using --limit.
    stats = Stats()
    for task_id in range(1, 11):
        stats.task_total[task_id] = 0
    for triple in all_triples:
        stats.task_total[triple[0]] += 1

    print(f"  {len(all_triples):,} triples to process.")

    # ------------------------------------------------------------------ #
    # Pre-flight: step 7 — token count pre-flight
    # ------------------------------------------------------------------ #
    total_pairs   = sum(EXPECTED_PERSONA_COUNTS.values())
    prefix_tokens = await count_prefix_tokens(
        client, system_template, user_template,
        task_text, rubric_text, valid_scores_str, persona_text,
        task10_image_bytes, task10_image_media_type,
    )

    # Estimated cost
    remaining  = len(all_triples)
    avg_prefix = (
        sum(prefix_tokens[t][p] for t in prefix_tokens for p in prefix_tokens[t])
        / max(1, total_pairs)
    )
    est_input_tokens  = remaining * (avg_prefix + 100 + 512)
    est_output_tokens = remaining * 60
    est_cost          = est_input_tokens * INPUT_RATE + est_output_tokens * OUTPUT_RATE
    print(f"\nEstimated remaining cost:")
    print(f"  Input tokens  : {est_input_tokens/1e6:.2f}M  (${est_input_tokens * INPUT_RATE:.2f})")
    print(f"  Output tokens : {est_output_tokens/1e6:.2f}M  (${est_output_tokens * OUTPUT_RATE:.2f})")
    print(f"  Total estimate: ~${est_cost:.2f} (before cache discounts)")

    # ------------------------------------------------------------------ #
    # Pre-flight: step 8 — confirm
    # ------------------------------------------------------------------ #
    print(f"\nReady to process {len(all_triples):,} triples.")
    answer = input("Proceed? [y/N] ").strip().lower()
    if answer not in ("y", "yes"):
        print("Aborted.")
        return

    # ------------------------------------------------------------------ #
    # Startup: open output files
    # ------------------------------------------------------------------ #
    output_manager = OutputManager(output_dir)
    await output_manager.open_all()

    # ------------------------------------------------------------------ #
    # Run workers
    # ------------------------------------------------------------------ #
    queue: asyncio.Queue[tuple[int, int, int]] = asyncio.Queue()
    for triple in all_triples:
        await queue.put(triple)

    tpm_tracker    = TPMTracker()
    rpm_tracker    = RPMTracker()
    shutdown_event = asyncio.Event()

    # Graceful shutdown handler — cross-platform.
    # On Unix/macOS: loop.add_signal_handler schedules the callback as a proper
    # event-loop callback, which is the asyncio-safe approach.
    # On Windows:    loop.add_signal_handler raises NotImplementedError, so we
    # fall back to signal.signal. On Windows, CPython delivers SIGINT at a safe
    # bytecode boundary, making this approach safe in practice.
    inflight_msg_printed = False

    def handle_interrupt() -> None:
        nonlocal inflight_msg_printed
        if not inflight_msg_printed:
            print(
                "\n\n*** INTERRUPT RECEIVED ***\n"
                "Waiting for in-flight requests to complete before exiting.\n"
                "WARNING: A second interrupt risks double-charging for outstanding calls.\n"
            )
            inflight_msg_printed = True
        shutdown_event.set()

    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGINT, handle_interrupt)
    except NotImplementedError:
        # Windows fallback
        signal.signal(signal.SIGINT, lambda sig, frame: handle_interrupt())

    start_time = time.monotonic()
    total_work  = len(all_triples)

    last_milestone   = 0
    last_status_time = time.monotonic()

    async def status_printer() -> None:
        nonlocal last_milestone, last_status_time
        warned_tasks: set[int] = set()
        while not shutdown_event.is_set() or stats.in_flight > 0:
            await asyncio.sleep(5)
            now  = time.monotonic()
            done = (
                stats.completed + stats.wrong_structure + stats.invalid_values
                + stats.retry_later + stats.bad_requests + stats.unexpected
            )

            # Every 60s
            if now - last_status_time >= 60:
                print("\n" + format_status(stats, total_work, start_time, tpm_tracker, rpm_tracker))
                last_status_time = now

            # Every 1,000 calls
            if done >= last_milestone + 1000:
                last_milestone = (done // 1000) * 1000
                print("\n" + format_status(stats, total_work, start_time, tpm_tracker, rpm_tracker))

            # Score distribution warnings per completed task
            for task_id in range(1, 11):
                if task_id in warned_tasks:
                    continue
                if stats.task_done.get(task_id, 0) >= stats.task_total.get(task_id, -1):
                    dist       = stats.score_dist[task_id]
                    total_task = sum(dist.values())
                    if total_task > 0:
                        for sc, cnt in dist.items():
                            if cnt / total_task > 0.80:
                                print(
                                    f"\nWARNING: Task {task_id} score distribution anomaly: "
                                    f"score {sc} = {100*cnt/total_task:.1f}% of responses."
                                )
                    warned_tasks.add(task_id)

    pbar = tqdm(total=total_work, unit="call", dynamic_ncols=True)

    status_task  = asyncio.create_task(status_printer())
    worker_tasks = [
        asyncio.create_task(
            worker(
                worker_id=i,
                queue=queue,
                skip_set=skip_set,
                shutdown_event=shutdown_event,
                client=client,
                system_template=system_template,
                user_template=user_template,
                task_text=task_text,
                rubric_text=rubric_text,
                valid_scores_str=valid_scores_str,
                valid_scores_set=valid_scores_set,
                persona_text=persona_text,
                responses=responses,
                task10_image_bytes=task10_image_bytes,
                task10_image_media_type=task10_image_media_type,
                prefix_tokens=prefix_tokens,
                tpm_tracker=tpm_tracker,
                rpm_tracker=rpm_tracker,
                output_manager=output_manager,
                stats=stats,
                pbar=pbar,
            )
        )
        for i in range(NUM_WORKERS)
    ]

    # Wait for queue to drain or shutdown
    try:
        await queue.join()
    except Exception:
        pass

    shutdown_event.set()
    pbar.close()

    # Wait for all in-flight requests to finish
    if stats.in_flight > 0:
        print(f"\nWaiting for {stats.in_flight} in-flight requests to complete...")
        while stats.in_flight > 0:
            await asyncio.sleep(0.5)
            print(f"  {stats.in_flight} still in-flight...", end="\r")

    for t in worker_tasks:
        t.cancel()
    status_task.cancel()

    await output_manager.close_all()

    # ------------------------------------------------------------------ #
    # Final summary
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(format_status(stats, total_work, start_time, tpm_tracker, rpm_tracker))

    # Token verification
    avg_prefix_actual = (
        sum(prefix_tokens[t][p] for t in prefix_tokens for p in prefix_tokens[t])
        / max(1, total_pairs)
    )
    expected_input = len(all_triples) * (avg_prefix_actual + 100 + 512)
    if expected_input > 0:
        deviation = abs(stats.input_tokens - expected_input) / expected_input
        if deviation > 0.15:
            print(
                f"\nWARNING: Actual input tokens ({stats.input_tokens:,}) deviate "
                f"{100*deviation:.1f}% from pre-flight estimate ({expected_input:,.0f})."
            )

    print("\nDone.")

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grading pipeline: generate persona grades via Gemini 2.5 Flash-Lite."
    )
    parser.add_argument(
        "--essay-set", type=int, default=DEFAULT_ESSAY_SET_FILTER,
        metavar="N", help="Only process triples from task N (1–10). Default: all tasks."
    )
    parser.add_argument(
        "--limit", type=int, default=DEFAULT_LIMIT,
        metavar="N", help="Only dispatch N unprocessed triples globally. Default: no limit."
    )
    args = parser.parse_args()

    if args.essay_set is not None and not (1 <= args.essay_set <= 10):
        sys.exit("ERROR: --essay-set must be between 1 and 10.")
    if args.limit is not None and args.limit <= 0:
        sys.exit("ERROR: --limit must be a positive integer.")

    asyncio.run(run(essay_set_filter=args.essay_set, limit=args.limit))


if __name__ == "__main__":
    main()