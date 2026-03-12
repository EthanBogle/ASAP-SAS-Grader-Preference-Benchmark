# Grading Pipeline — Python Implementation Specification (Revised 3)

## 1. Project Context

This pipeline makes individual API calls to **Gemini 2.5 Flash-Lite** (Google AI Studio,
paid Tier 1) to produce gold-label grades for an automated essay scoring benchmark.

### Script location
```
persona_grade_acquisition/generate_persona_grades.py
```

### Scale
- **10 tasks**, each with a variable number of grader personas (7, 7, 7, 5, 6, 7, 10, 5, 7, 8)
  → **69 (task, persona) pairs** total
- **22,267 student responses** across the 10 tasks (not evenly distributed; upper bound
  ~2,500/task)
- **~172,500 total API calls** (one per task × persona × response triple)
- Each call is fully independent

### Cost estimate
~$38 USD upper bound (assuming no caching). Many prefixes exceed the 1,024-token implicit
caching minimum for Flash-Lite, so cache hits are expected for a meaningful fraction of
calls.

### Time estimate
~90 minutes wall time at full async throughput under Tier 1 TPM limit (4M TPM).

---

## 2. Global Constants

These appear at the top of the script and are the single source of truth for all
configurable paths and defaults. All paths are expressed relative to the **project root**
and resolved at runtime via:
```python
PROJECT_ROOT = Path(__file__).parent.parent
```

```python
# Paths (relative to project root)
TEMPLATE_PATH    = "data/text_files/grading_instruction_template.txt"
TASK_DATA_DIR    = "data/text_files"
STUDENT_DATA_DIR = "data/split_datasets"
OUTPUT_DIR       = "persona_grade_acquisition/output"

# Rate management
NUM_WORKERS      = 200          # coroutines; also the effective max in-flight requests
TPM_LIMIT        = 4_000_000    # Tier 1 limit
TPM_HEADROOM     = 0.95         # target 95% of TPM_LIMIT; dispatch pauses above this
WINDOW_SECONDS   = 60           # sliding window width for TPM tracking

# Retry
MAX_RETRIES      = 5
BASE_DELAY       = 1.0          # seconds
MAX_DELAY        = 60.0         # seconds

# CLI defaults (overridden by command-line arguments if supplied)
DEFAULT_ESSAY_SET_FILTER = None  # None = process all tasks
DEFAULT_LIMIT            = None  # None = no limit
```

---

## 3. Model Configuration

| Parameter         | Value                    |
|-------------------|--------------------------|
| Model             | `gemini-2.5-flash-lite`  |
| Temperature       | `0.0`                    |
| Thinking budget   | `0` (set explicitly)     |
| Max output tokens | `512`                    |
| Response MIME     | `application/json`       |

### API access
- Library: `google-genai` Python SDK
- Authentication: `GOOGLE_API_KEY` environment variable (loaded via `python-dotenv`
  at startup; never hard-coded)
- Endpoint: Google AI Studio (not Vertex AI)

---

## 4. Rate Limits (Tier 1, Flash-Lite)

| Dimension            | Limit         |
|----------------------|---------------|
| Requests per minute  | 4,000 RPM     |
| Tokens per minute    | 4,000,000 TPM |
| Requests per day     | Unlimited     |

### Rate management strategy

**Concurrency:** `NUM_WORKERS` coroutines pull from the work queue. Since each worker
handles exactly one request at a time, `NUM_WORKERS` is also the maximum number of
simultaneous in-flight requests. No separate semaphore is needed.

**TPM smoothing:** A sliding window counter tracks the total tokens consumed in the last
`WINDOW_SECONDS` seconds. Before dispatching each request, the pipeline estimates its
token cost as:
```python
estimated_tokens = prefix_tokens[task_id][persona_id] + len(response_text) / 4 + 512
```
where `prefix_tokens` is populated during pre-flight via the `count_tokens` API endpoint
(see Section 13). If dispatching would push the window above `TPM_LIMIT * TPM_HEADROOM`
(3,800,000 tokens), the worker waits until the window clears.

After each response is received, the sliding window is updated with the **actual**
`prompt_tokens` value from `usage_metadata`, replacing the estimate for that request.

**Why proactive smoothing, not just backoff?** With 200 workers starting simultaneously,
all 200 fire in the first millisecond before backoff can intervene, producing an initial
spike of 429 responses. Each 429 consumes one RPM slot without producing useful output.
Smoothing prevents this waste. Backoff remains as the response mechanism for 429s that
occur despite smoothing.

### Errata:

**TPM tracking:** The sliding window TPM tracker must be updated using the sum of both prompt tokens and output tokens (`prompt_tokens + candidates_token_count`), as Gemini TPM limits apply to total token throughput, not just input tokens.

**TPM tracker implementation:** The tracker must maintain a running total (`O(1)`) rather than summing the event list on each read, and must return a mutable event reference from `add()` so callers can update it via `update_event()`. This avoids both event-loop lag under 200 concurrent workers and the race condition where two workers with identical estimates corrupt each other's tracking entries.

---

## 5. Input Data Structure

### 5a. Prompt template
**Path:** `data/text_files/grading_instruction_template.txt` (constant `TEMPLATE_PATH`)

The file contains a `---SYSTEM---` section and a `---USER---` section. Everything between
`---SYSTEM---` and `---USER---` is the system prompt template; everything after `---USER---`
is the user message template.

```
---SYSTEM---

<instructions>
Score the student response using the rubric and your grading persona.
Valid scores: [valid_scores]
Respond in JSON with the following fields:
  - "explanation": a brief justification for the score
  - "score": an integer from the valid scores listed above
</instructions>

<task>
[task]
</task>

<rubric>
[rubric]
</rubric>

<grader_persona>
[grader_persona]
</grader_persona>

---USER---

<student_response>
[student_response]
</student_response>
```

Placeholders replaced at runtime:
- `[valid_scores]` — e.g. `0, 1, 2` or `0, 1, 2, 3`
- `[task]` — full task description
- `[rubric]` — scoring rubric text
- `[grader_persona]` — persona specification text
- `[student_response]` — the student's essay response

### 5b. Per-task data files
**Root:** `data/text_files/` (constant `TASK_DATA_DIR`)

```
data/text_files/
  task_1/
    task.txt
    rubric.txt
    valid_scores.txt          # e.g. "0, 1, 2, 3"
    personas/
      persona_1/
        grader_persona.txt    # required; other files in this folder are ignored
      persona_2/
        grader_persona.txt
      ...
  task_2/
  ...
  task_10/
    task.txt                  # contains [experiment_setup_image] placeholder
    rubric.txt
    valid_scores.txt
    experiment_setup_image.jpg  # or .png; either is accepted
    personas/
      ...
```

**Persona validation:** Personas are 1-indexed. On startup, for each task, the pipeline
verifies:
- The number of `persona_N` folders matches the expected count (7, 7, 7, 5, 6, 7, 10, 5, 7, 8)
- No gaps exist: if 7 are expected, `persona_1` through `persona_7` must all be present
- No unexpected `persona_N` folders exist beyond the expected count
- Each persona folder contains `grader_persona.txt`

If any check fails, halt immediately with a descriptive error message.

**`valid_scores.txt` parsing:**
```python
valid_scores = set(int(x.strip()) for x in content.split(","))
```

### 5c. Student responses
**Root:** `data/split_datasets/` (constant `STUDENT_DATA_DIR`)

Files: `essay_set_1.tsv` through `essay_set_10.tsv`

Each TSV has two columns:
- `Id` — integer, unique across all essay sets
- `EssayText` — the student's response text

### 5d. Triple index
Before running, the pipeline constructs a complete list of all
`(task_id, persona_id, response_id)` triples. `response_id` corresponds to the `Id`
column of the TSV. "Student ID" is not used anywhere in this codebase.

---

## 6. Prompt Construction

### Standard case (tasks 1–9)

```python
system_prompt = system_template
system_prompt = system_prompt.replace("[valid_scores]",    valid_scores_str[task_id])
system_prompt = system_prompt.replace("[task]",            task_text[task_id])
system_prompt = system_prompt.replace("[rubric]",          rubric_text[task_id])
system_prompt = system_prompt.replace("[grader_persona]",  persona_text[task_id][persona_id])

user_message = user_template.replace("[student_response]", response_text)
```

Passed to the API as:
```python
system_instruction = system_prompt
contents = user_message
```

### Task 10 special case (multimodal)

`task.txt` for Task 10 contains `[experiment_setup_image]` at the position where a diagram
appears in the original document. The image contains information essential to scoring and
cannot be replaced with a text description.

**# TASK 10 SPECIAL CASE — multimodal prompt construction**

The system prompt is built as an ordered parts list:

1. Fill all other placeholders in `system_template` as usual for tasks 1–9
2. Split the resulting system string on `[experiment_setup_image]` → `before_text`, `after_text`
3. Load `experiment_setup_image.jpg` (or `.png`) from the `task_10` folder
4. Base64-encode the image bytes
5. Build the content list:
   ```python
   [
       {"type": "text",  "text": before_text},
       {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_data}},
       {"type": "text",  "text": after_text},
   ]
   ```
6. Pass this list as `system_instruction`; the user turn is a plain string as usual

The image appears at the same position it occupies in the original document. The entire
system prompt prefix (including image bytes) is identical across all Task 10 calls for a
given persona and is therefore eligible for implicit caching.

### Errata

**Task 10 multimodal format:** The content-part format shown in Section 6 (`{"type": "image", "source": {"type": "base64", ...}}`) is Anthropic API syntax and is not recognized by the `google-genai` SDK. The image must instead be constructed using `types.Part.from_bytes(data=raw_image_bytes, mime_type=...)`, and the system instruction must be passed as a `types.Content` object with a parts list rather than a plain list of dicts:

```python
system_instruction = types.Content(
    parts=[
        types.Part.from_text(text=before_text),
        types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
        types.Part.from_text(text=after_text),
    ]
)
```

The image file should be loaded as raw bytes (`Path.read_bytes()`), not base64-encoded; the SDK handles encoding internally.

---

## 7. Output Files

All output files live in `OUTPUT_DIR` (`persona_grade_acquisition/output`), which is
created on startup if it does not exist. On startup, all output files that exist are read
to build the skip set.

### 7a. `results.jsonl` — validated results
```json
{
  "task_id": 1,
  "persona_id": 3,
  "response_id": 10045,
  "score": 2,
  "explanation": "...",
  "prompt_tokens": 1854,
  "output_tokens": 47,
  "cached_tokens": 512,
  "thinking_tokens": 0,
  "finish_reason": "STOP",
  "timestamp": "2025-03-07T14:23:01Z",
  "model": "gemini-2.5-flash-lite",
  "attempt": 1
}
```

### 7b. `wrong_structure.jsonl` — unparseable or schema-violating responses
Response was not parseable as JSON, was valid JSON but missing expected keys, or had a
`score` field of the wrong type (schema enforcement failure). A `finish_reason` of
`MAX_TOKENS` suggests the 512-token cap may be too tight.
```json
{
  "task_id": 1,
  "persona_id": 3,
  "response_id": 10045,
  "raw_response": "...",
  "finish_reason": "MAX_TOKENS",
  "timestamp": "...",
  "attempt": 2
}
```

### 7c. `invalid_values.jsonl` — valid structure, invalid field values
Response parsed correctly with right keys and types, but `score` was not in the valid set
for that task, or `explanation` was an empty string.
```json
{
  "task_id": 1,
  "persona_id": 3,
  "response_id": 10045,
  "score": 5,
  "explanation": "...",
  "finish_reason": "STOP",
  "timestamp": "...",
  "attempt": 1
}
```

### 7d. `retry_later.jsonl` — transient infrastructure failures
Covers two causes, distinguished by `failure_reason`:
- `"timeout"` — server accepted the request but no response was received
- `"max_retries"` — too many consecutive 429 or 5xx errors for this triple

Entries in `retry_later.jsonl` are **not** added to the skip set on startup. They are
re-queued and retried automatically on the next run of the script. To permanently skip a
triple, it must be manually moved to another output file or removed.
```json
{
  "task_id": 1,
  "persona_id": 3,
  "response_id": 10045,
  "failure_reason": "timeout",
  "timestamp": "...",
  "attempt": 3
}
```

### 7e. `bad_request.jsonl` — HTTP 400 errors
The request was rejected by the API as malformed. Indicates a prompt construction problem
on our end. Not auto-retried. Each 400 triggers a loud console warning, because
accumulation of 400s may indicate a systematic issue requiring investigation.
```json
{
  "task_id": 1,
  "persona_id": 3,
  "response_id": 10045,
  "error_message": "...",
  "timestamp": "...",
  "attempt": 1
}
```

### 7f. `unexpected_error.jsonl` — unrecognised exceptions
Any exception not covered by the explicit error handling cases above (429, 5xx, 400,
401/403/404, timeout). This includes unexpected SDK exception types and novel error
conditions not anticipated in this spec. Because the cause is unknown, the triple is not
added to the skip set, so it will be re-queued on the next run in case the cause was
transient. Each entry triggers a loud console warning including the full exception type and
message so that recurring patterns can be identified.
```json
{
  "task_id": 1,
  "persona_id": 3,
  "response_id": 10045,
  "exception_type": "SomeUnexpectedError",
  "exception_message": "...",
  "timestamp": "...",
  "attempt": 1
}
```

### Write safety
All files are written in **append mode with per-line flushing**. On startup, if any line
in any output file fails to parse as valid JSON, the pipeline halts immediately and reports
the filename and line number so the partial line can be manually removed before re-running.

### Errata

**File locking:** Each output file must have its own lock rather than sharing a single global lock, so that concurrent writes to different files do not unnecessarily serialize each other.

---

## 8. Skip Set and Resume Logic

On startup, the pipeline reads output files and builds the skip set:

```python
skip_set = set()
# populated from: results.jsonl, wrong_structure.jsonl, invalid_values.jsonl,
#                 bad_request.jsonl
# NOT populated from: retry_later.jsonl, unexpected_error.jsonl (re-queued automatically)
```

Any triple in the skip set is not added to the work queue.

**Thread safety note:** `asyncio` is single-threaded — only one coroutine executes at any
moment, with context switches at `await` points only. The skip set and all in-memory
counters are safe to read and write without locking. This would not hold if
`asyncio.run_in_executor()` were used, which this pipeline does not do.

---

## 9. Error Handling Reference

| Error                              | Action                                                             |
|------------------------------------|--------------------------------------------------------------------|
| HTTP 429 (rate limit)              | Retry with exponential backoff; respect `Retry-After` if present  |
| HTTP 500 / 503 (server error)      | Retry with exponential backoff                                     |
| MAX_RETRIES exhausted              | Log to `retry_later.jsonl` with `failure_reason: "max_retries"`   |
| Network timeout                    | Log to `retry_later.jsonl` with `failure_reason: "timeout"`       |
| Malformed / schema-violating JSON  | Log to `wrong_structure.jsonl`; do not retry                      |
| Valid JSON, invalid field values   | Log to `invalid_values.jsonl`; do not retry                       |
| HTTP 400 (bad request)             | Log to `bad_request.jsonl`; print console warning; do not retry   |
| HTTP 401 / 403 (auth error)        | Fatal halt                                                         |
| HTTP 404 (model not found)         | Fatal halt                                                         |
| Any other / unrecognised exception | Log to `unexpected_error.jsonl`; print console warning; continue  |

### Backoff parameters
```
MAX_RETRIES = 5
BASE_DELAY  = 1.0   # seconds
MAX_DELAY   = 60.0  # seconds
JITTER      = true  # uniform random ±30% of computed delay
```
Formula: `delay = min(BASE_DELAY * 2^(attempt - 1) + jitter, MAX_DELAY)`

Attempt counter is 1-indexed (first attempt = 1; first retry = 2).

---

## 10. Async Architecture

### Worker pool
`NUM_WORKERS = 200` coroutines pull `(task_id, persona_id, response_id)` triples from an
`asyncio.Queue`. This avoids materializing all ~172,500 prompts in memory simultaneously.
With one in-flight request per worker, `NUM_WORKERS` is also the effective concurrency cap.

Each worker loop:
1. Pull a triple from the queue
2. Confirm it is not in the skip set (startup race guard)
3. Construct the prompt
4. Check TPM sliding window; wait if at headroom limit
5. Make the API call
6. Update sliding window with actual token count from `usage_metadata`
7. Validate response
8. Write result to the appropriate output file
9. Update in-memory stats
10. Loop

### Errata

**Worker queue polling:** Workers must block on `asyncio.wait_for(queue.get(), timeout=1.0)` rather than using `get_nowait()` with a manual sleep fallback, to avoid CPU thrash from 200 workers polling every 10ms.

---

## 11. Validation Rules

Structured output (`response_mime_type = "application/json"`) enforces the response schema
at the API level. The response schema should specify `score` as an integer type and
`explanation` as a string type. Client-side validation on receipt:

| Check                                        | Failure destination     |
|----------------------------------------------|-------------------------|
| Response parses as valid JSON                | `wrong_structure.jsonl` |
| Keys `explanation` and `score` present       | `wrong_structure.jsonl` |
| `score` is integer type (schema enforcement) | `wrong_structure.jsonl` |
| `score` is in valid score set for this task  | `invalid_values.jsonl`  |
| `explanation` is a non-empty string          | `invalid_values.jsonl`  |

If `score` is of the wrong type despite schema enforcement, that indicates a constrained
generation failure and belongs in `wrong_structure.jsonl`.

---

## 12. Command-Line Interface

```
python generate_persona_grades.py [--essay-set N] [--limit N]
```

| Argument        | Default constant                  | Behavior                                              |
|-----------------|-----------------------------------|-------------------------------------------------------|
| `--essay-set N` | `DEFAULT_ESSAY_SET_FILTER = None` | Only process triples from task N (1–10). None = all.  |
| `--limit N`     | `DEFAULT_LIMIT = None`            | Only dispatch N unprocessed triples globally. None = no limit. |

`--limit` is most useful in conjunction with `--essay-set` for targeted testing.

---

## 13. Pre-flight Checks

Run before any generation calls are dispatched:

1. Verify `GOOGLE_API_KEY` is set and non-empty
2. Call the model metadata endpoint (`client.models.get("gemini-2.5-flash-lite")`) to
   confirm authentication and model availability — **this call is not billed**. Halt on
   401/403 or 404.
3. Validate all input files:
   - Template is present and contains both `---SYSTEM---` and `---USER---` delimiters
   - All task directories and required files (`task.txt`, `rubric.txt`, `valid_scores.txt`) exist
   - Persona folder counts match expected counts; each persona folder contains `grader_persona.txt`
   - All TSV files are present and have `Id` and `EssayText` columns
   - For Task 10: `experiment_setup_image.jpg` or `.png` is present in the `task_10` folder
4. Load all output files; halt with filename and line number if any line fails to parse
5. Build the complete triple index; apply `--essay-set` and `--limit` filters; print final count
6. Print how many triples are already in the skip set, and how many are in `retry_later.jsonl`
   and `unexpected_error.jsonl` (to be re-queued)
7. **Token count pre-flight (not billed):**
   - Call `count_tokens` on one representative filled system prompt per (task, persona) pair
     (69 calls total), using a short placeholder for `[student_response]`
   - Store these as `prefix_tokens[task_id][persona_id]`
   - Use these to compute per-dispatch token estimates:
     `estimated_tokens = prefix_tokens[task_id][persona_id] + len(response_text) / 4 + 512`
   - Print estimated remaining cost:
     - Input: `sum over remaining triples of estimated_tokens * input_rate`
     - Output: `remaining_triples * ~60 * output_rate`
8. Prompt user to confirm before starting

---

## 14. Monitoring and Status Output

Uses `tqdm` for a live progress bar, supplemented by structured status prints every
60 seconds and on each 1,000-call milestone:

```
[14:23:01] Progress: 45,231 / 172,500 (26.2%) | Elapsed: 00:29:14 | ETA: 01:22:31
  Completed: 45,231  |  Wrong structure: 2  |  Invalid values: 1  |  Retry later: 1
  Bad requests: 0    |  Unexpected errors: 0  |  Retries: 17      |  In-flight: 187
  Tokens — Input: 82.4M  |  Output: 2.7M  |  Cached: 18.3M  |  Thinking: 0
  TPM (last 60s): 3,241,000 / 4,000,000   |  RPM (last 60s): 1,502 / 4,000
  Avg latency: 1.84s  |  P95 latency: 3.21s
  Score dist (task 1): {0: 12.3%, 1: 31.4%, 2: 38.2%, 3: 18.1%}
```

### Score distribution warnings
After each task completes, if any single score value accounts for more than 80% of
responses for that task, print a warning. The pipeline continues regardless.

### Token verification
On completion, compare `prompt_tokens_sum` against the pre-flight estimate. If deviation
exceeds ±15%, log a warning.

### Cache tracking
`cached_tokens` is recorded per-call from `usage_metadata` and summed in the status
display. Cache hits are expected and displayed as a cost-saving indicator.

### Thinking tokens
`thinking_tokens` should be 0 for every call. A non-zero value indicates a configuration
error and triggers a console warning.

### Errata

**Score distribution warning:** `task_total` for each task must be computed from the triples actually scheduled for the current run (after applying skip set, `--essay-set`, and `--limit` filters), not from the raw dataset size. Otherwise the completion condition may be unreachable when resuming a partial run.

---

## 15. Graceful Shutdown

On `SIGINT` / `KeyboardInterrupt`:
1. **Immediately** print a prominent message confirming the interrupt has been received,
   that the pipeline is waiting for in-flight requests to complete before exiting, and that
   a second interrupt risks double-charging for any outstanding calls.
2. Stop pulling new items from the queue.
3. Display a live count of outstanding in-flight requests, updated as each one completes,
   so the user can track progress toward clean shutdown.
4. Allow all in-flight requests to complete (do not cancel them).
5. Flush and close all output files.
6. Print a final summary: completed, wrong structure, invalid values, retry later,
   bad requests, unexpected errors, retries.
7. Exit cleanly.

On next run, the skip set and retry logic handle everything automatically.

### Errata

**Signal handling:** On Unix/macOS, loop.`add_signal_handler(signal.SIGINT, handler)` must be used for asyncio-safe signal delivery. On Windows, where this raises `NotImplementedError`, `signal.signal` is an acceptable fallback because CPython delivers `SIGINT` at a safe bytecode boundary on that platform. The implementation should try the preferred path and fall back automatically.

---

## 16. Dependencies

```
google-genai       # Google AI Python SDK
asyncio            # stdlib
aiofiles           # async file I/O
tqdm               # progress bar (assumed installed)
python-dotenv      # loads GOOGLE_API_KEY from .env file
```

Python version: 3.10+

---

## 17. Post-processing (out of scope)

This script only produces output files. A separate script will handle joining results with
response metadata, aggregating scores across personas, computing inter-persona agreement,
and producing analysis outputs. The pipeline script must not attempt any of this.

---

## 18. Known Limitations and Accepted Imperfections

- **Deterministic non-retries:** Wrong-structure and invalid-value responses are not
  retried because temperature 0 means a retry produces an identical result at extra cost.
  Manual inspection required.
- **Timeout double-billing:** Timed-out calls may have been processed server-side and
  billed. On a stable connection, timeouts are expected to be rare-to-nonexistent.
- **Task 10 multimodal:** Image is base64-encoded inline per-call. Implicit caching of the
  system prompt prefix (including image bytes) is expected to apply across calls sharing
  the same (task, persona) pair.
- **Score distribution warnings are non-actionable:** An anomalous distribution at this
  stage cannot be corrected in the pipeline; the warning is informational only.
- **Pre-flight token counts use a placeholder response:** The 69 `count_tokens` pre-flight
  calls use a short fixed placeholder for `[student_response]`. Actual prompt tokens vary
  slightly by response length; the estimate is accurate for the prefix and approximate for
  the variable portion.