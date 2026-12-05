# HTTP API

**English** · [简体中文](../docs_zh/http-api.md)

Use the local HTTP service for text and image decisions in the TypeSafe System One format.
Use the local media extension for inline audio or video. The loaded checkpoint determines
the supported inputs. [TypeSafe System One](https://docs.typesafe.ai/api/system-one) ·
[Local input support](multimodal.md#backbones-and-input-types)

## Start the service

From the checkout root, install the server extra and point it at a trained native checkpoint.
This example loads the published Qwen3.5-4B checkpoint on CPU when the first request arrives.

```bash
python -m pip install -e '.[multimodal,serve]'
LAYA_MULTIMODAL_MODEL="$PWD/models/jev-multimodal-qwen3.5-4b" \
LAYA_HOST=127.0.0.1 LAYA_DEVICE=cpu LAYA_PRELOAD=0 laya-multimodal-serve
```

Send requests from another terminal. `curl -fsS http://127.0.0.1:8000/health` checks that
the service responds. Use `create_app()` to embed the FastAPI app in an ASGI server, or
`create_app(router)` to supply a configured router.
[Download the checkpoint](multimodal.md) · [Use the SDKs](multimodal-clients.md)

The Python framework adapters share a client for `POST /v1/systemone`. Their `base_url`
accepts the service root or the complete endpoint. The client follows redirects only when
the scheme, host and effective port match the original request.
[Tool selection over HTTP](tools.md#6-remote-http-mode-laya-multimodal-serve) · [MCP client](cli-mcp.md#mcp-server)

## Endpoints

| Endpoint | Use |
| --- | --- |
| `POST /v1/systemone` | Answer named questions about shared text or named PNG/JPEG assets, including a single Box per question. |
| `POST /v1/systemone/batch` | Apply shared questions to several states with the local batch extension. |
| `POST /v1/multimodal` | Submit inline image, audio or video bytes with optional context. |
| `GET /v1/models` | List configured model names and aliases. |
| `GET /health` | Check liveness and, when authorized, loaded checkpoint details. |
| `POST /v1/route` | Inspect checkpoint routing. |

### `POST /v1/systemone`

Use a public model name and a shared `state`. Each key in `questions` identifies an independent
question about that input, and the response uses the same key. To apply the same questions to
several independent inputs, use `states` in the batch extension.

```bash
curl -fsS http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "jev-mm-latest",
  "state": "I was charged twice this month, I want my money back",
  "questions": {
    "queue":   {"type": "choice", "instructions": "Which team?",
                "criteria": {"billing": "billing and refunds", "tech": "login and app issues",
                             "other": "everything else"}},
    "urgency": {"type": "score", "instructions": "How quickly should the team respond?",
                "criteria": ["routine", "same-day response", "immediate intervention"]}
  }
}'
```

| field | required | meaning |
|---|---|---|
| `state` | yes | the text, JSON object, or array shared by the questions |
| `questions` | yes | Nonempty map from question ID to a Choice, Noul, Score or Box question. Box uses an uploaded image. |
| `model` | yes for System One | Name from `GET /v1/models`. Both `jev-mm-latest` and `jev-latest` select the deployment's default. |
| `assets` | no | image reference map with inline PNG/JPEG data or multipart file part names |
| `task` | no | select a registered checkpoint by name when `model` is omitted |
| `lang` | no | optional language metadata for an attached engine |
| `lang_guess` | no | optional language hint for routing diagnostics |
| `max_len` | no | Override for each processed prompt's token budget, bounded by `LAYA_MAX_TOKEN_BUDGET`. The System One per-request limit also applies. |
| `head_max_len` | no | reserved for backends that support a separate option budget. Native checkpoints use `max_len` |
| `min_confidence` | no | abstention threshold: a number in `[0.0, 1.0]`, or a per-bucket map keyed by option-count bucket (`{"choice:3-5": 0.9, "default": 0.4}`) so the threshold can differ by option count; an answer whose `answer_confidence` falls below its own threshold comes back marked `low_confidence`, and the answer itself is kept |

`model`, `task`, `lang`, `lang_guess`, `max_len`, `head_max_len` and `min_confidence` control
routing and inference. Omitted controls use the deployment defaults. Configure prediction hooks in the server process.
Sending `hooks`, `on_predict_start`, `on_predict_end`, `hooks_raise` or `hooks_timeout` in an HTTP
request returns `422`. Use `assets` for System One images and `/v1/multimodal` for inline files.

System One validation accepts 1–255 Choice options and 1–10 ordered Score levels. Noul accepts
optional `true` and `false` criteria. Box uses `instructions` to identify the target. Instructions
and individual descriptions can be strings, objects, arrays or `null`. Omitted or null instructions
use the question type's default. A null Score description keeps its index and appears as an empty
string in `legend`. The local text extension can omit `model` to use automatic routing. Local SDKs
also accept Choice label arrays, `option_order` for decision questions and `labels` for Noul.
[TypeSafe Advanced](https://docs.typesafe.ai/primitives/advanced) · [OpenAPI](https://api.typesafe.ai/openapi.json)

### Image assets and single-box questions

Send `TypeSafe-Danger-Zone-Images: true` with image or box requests. Both sides of each
PNG or JPEG must be between 280 and 1,568 pixels. Put each image
under a reference in `assets` and use the reference in a string value in `state`,
`instructions` or `criteria`. Reusing the reference places the image at each occurrence.
Use an array of image references followed by a text value to place the images before
the text in the native model prompt.
A `box` question selects one search image. With several images in state, name the target
path in backticks, such as `frames[1].photo`. You can also reference an image in
`instructions` as a visual example. A Box with several possible search images needs an
explicit target. The response gives `left`, `top`, `right` and `bottom` in `[0, 1]`
and a confidence from the checkpoint's localization quality readout.

The following request attaches the bundled coffee photo. The string `coffee-ref` in
`state.photo` resolves to `assets["coffee-ref"]`, whose `part` points to the multipart field
`photo`. [Request JSON](project-readme/assets/recorded-examples/systemone-box-request.json) ·
[Photo and native prediction](grounding.md#prediction-contract)

```bash
samples=docs/project-readme/assets/recorded-examples
curl -fsS http://127.0.0.1:8000/v1/systemone \
  -H 'TypeSafe-Danger-Zone-Images: true' \
  -F "request=<$samples/systemone-box-request.json;type=application/json" \
  -F "photo=@$samples/coffee.png;type=image/png"
```

The recorded HTTP response has 269 input tokens, zero output tokens and this `answers.target`
object. The structured HTTP state uses one Box question.
```json
{
  "type": "box",
  "box": {
    "left": 0.28951215744018555,
    "top": 0.05619452893733978,
    "right": 0.6514711976051331,
    "bottom": 0.6091340780258179
  },
  "confidence": 0.8449451923370361
}
```

For JSON uploads, give the asset `format` and `data_base64`. In a multipart upload, `part`
selects the file even if `data_base64` is present. The first part is the JSON request and
every file part belongs to one asset. Images must have sides between 280 and 1568 pixels
and may be at most 16 MiB. The image request body and expanded RGB buffers each have a
32 MiB limit. The configured checkpoint's token budget also applies. [TypeSafe Images](https://docs.typesafe.ai/images)

The Python and TypeScript SDKs accept JSON image assets and set the image header on the
request. [SDK examples](multimodal-clients.md#system-one-image-assets)

### Response

The single-request response has `model`, `answers` and `usage`. This response was recorded
from the billing case with `model` set to `jev-mm-latest` on a deployment named `jev-mm-qwen-4b`.
[Exact billing input](project-readme/assets/recorded-examples/requests.json) ·
[Full HTTP captures](project-readme/assets/recorded-examples/responses.json)

To send the same input from the checkout root, select the `billing` case and add the served alias.

```bash
python - <<'PY' | curl -fsS http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @-
import json
from pathlib import Path

samples = Path("docs/project-readme/assets/recorded-examples/requests.json")
case = json.loads(samples.read_text(encoding="utf-8"))["billing"]
print(json.dumps({"model": "jev-mm-latest", **case}))
PY
```

```json
{
  "model": "jev-mm-qwen-4b",
  "answers": {
    "route": {
      "type": "choice",
      "choice": "billing",
      "confidence": 0.999,
      "probabilities": {
        "billing": 0.9995,
        "technical": 0.0005
      }
    },
    "refund": {
      "type": "noul",
      "noul": 0.9975
    },
    "urgency": {
      "type": "score",
      "score": 0.7404999999999999,
      "confidence": 0.0,
      "probabilities": {
        "0": 0.444,
        "1": 0.3715,
        "2": 0.1845
      },
      "legend": {
        "0": "routine",
        "1": "time-sensitive",
        "2": "critical"
      }
    }
  },
  "usage": {
    "input_tokens": 255,
    "output_tokens": 0
  }
}
```

Each answer has the same ID as its question. A `choice` reports the selected option and
its distribution. A `score` reports the expected level index and a legend. A `noul`
reports the probability of yes. A `box` reports normalized coordinates and localization
confidence. Single System One requests using a public model name return renormalized Choice
and Score probabilities, which can have more than four decimal places. The native and extended
responses round each probability to four decimal places. [Probability precision](questions-and-answers.md#probability-precision)

`input_tokens` counts the prepared prompts across the executed questions. Native decisions
report `output_tokens` as zero. In extended responses, `usage.forward_passes` counts the
backbone calls that included that state, and `routing` identifies the checkpoint that answered.
`/v1/route` with `explain: true` can report language diagnostics.

The extended `gate` fields appear when `min_confidence` is set. `abstention` is
`passed`, `abstained` or `unevaluated`. The response also includes
`abstention_threshold` and marks low-confidence answers with `low_confidence: true`.
The `answer_confidence` used by the gate is the largest decision probability.

<a name="confidence-three-numbers-not-interchangeable"></a>

### Confidence fields

| Field | Meaning |
| --- | --- |
| Extended `answer_confidence` | Largest candidate probability, including for Score. The decision gate and ECE use this quantity. |
| Extended `confidence` | For Choice and Score, normalized entropy concentration. For Noul, the larger of the true and false probabilities. |
| System One `confidence` or extended `x_jev_confidence` | The TypeSafe-style confidence for Choice and Score. |
| Box `confidence` | Localization quality or a calibrated probability of IoU ≥ 0.5. |

For Choice with `k` candidates, TypeSafe-style confidence rescales the largest probability as
`(p_max − 1/k) / (1 − 1/k)`. For Score, subtract the probability-weighted distance to the most
probable level from 1 after dividing that distance by the uniform distribution's mean distance
to its center. The implementation clips the result at zero and returns 1 for a single level.
`laya_multimodal.jev_confidence(answer)` gives the same quantity before response rounding.
Validate a threshold using the field and checkpoint the application will consume.
[Local confidence fields](questions-and-answers.md#reading-confidence) · [Calibration](benchmarks.md#calibrate-confidence)

<a name="strict-jev-contract-laya_jev_strict"></a>

### System One response fields

The default single-request response has `model`, `answers` and `usage` with `input_tokens` and
`output_tokens`.

- a `choice` answer keeps `type`, `choice`, `probabilities` and `confidence`
- a `score` answer keeps `type`, `score`, `probabilities`, `confidence` and `legend`
- a `noul` answer keeps `type` and `noul`
- a `box` answer keeps `type`, `box` and `confidence`

The single-request projection applies TypeSafe-style Choice and Score confidence. System One
requests also return normalized distributions and compute `score` as the expected level of that
distribution. The `legend` preserves structured descriptions and image references. For a local
text request with automatic routing, set `LAYA_JEV_STRICT=0` to receive routing and truncation
details. Requests that name a public model or use TypeSafe image or context headers keep the
System One response. Batches default to extended fields and keep their confidence values when
strict field projection is enabled.

Successful responses also carry `Server-Timing: inference;dur=<ms>` and `X-Inference-Time-Ms`.

### Large choices with `LAYA_TOURNAMENT_GROUP`

Set a group size from 2 to 100 to score large choices by elimination. Each round passes its
group winners to the next round. Extended responses include `x_tournament.finalists` and
`x_tournament.rounds`. Eliminated options have zero probability.

The tournament acts on each state in a batch and sums the token usage across the rounds.
When narrowing needs to discard a supplied option order, the extension includes
`option_order_dropped`. Measure its effect on your own checkpoint and labelled split.
[Tournament evaluation](evals.md)

### `GET /v1/models`

Use the prediction Bearer key if the deployment sets `LAYA_API_KEY`. Each entry in `models`
has a `name`, `description`, and `release_date` for the current deployment. The default name
is `jev-mm-qwen-4b`. The published alias `jev-mm-latest` selects the deployment's default model.
Existing TypeSafe clients can keep sending `jev-latest` when they point to this server.
`POST /v1/systemone` returns the short name of the checkpoint that answered.

After downloading the published Qwen checkpoint, set `LAYA_SERVE_CONFIG=configs/serve.json`
to serve it as `jev-mm-qwen-4b`. To serve audio, add a trained, audio-capable Gemma checkpoint
to `models` and use its actual directory.

```json
{
  "default": "jev-mm-qwen-4b",
  "models": {
    "jev-mm-qwen-4b": "models/jev-multimodal-qwen3.5-4b",
    "jev-mm-gemma-e2b": "/path/to/trained-gemma-checkpoint"
  }
}
```

Sources can be Hub IDs, absolute paths or paths relative to the service's working directory.
The standalone server preloads Qwen by default. Set `LAYA_MODELS` to choose which checkpoints
to preload, or `LAYA_PRELOAD=0` to load checkpoints on demand. Without a profile,
`LAYA_MULTIMODAL_MODEL` selects a single checkpoint. Set `"model": "jev-mm-gemma-e2b"` in an audio request to
`/v1/multimodal`. [TypeSafe model listing](https://docs.typesafe.ai/models#listing-models)

The extended decision response includes `gate` details when a `min_confidence` policy
is applied. It records the threshold and the decision on whether to abstain.


### `GET /health`

Liveness is always open (no auth), and stays responsive during inference because the CPU-bound
forward pass runs on its own worker, not the event loop. The fields below liveness are not open on
a deployment that set `LAYA_API_KEY`: without the bearer, `/health` answers `{"status": "ok"}` and
nothing else, because the rest names resident checkpoints, their exact revision SHAs, the device
state and each checkpoint's last fallback reason, which quotes host hardware. A probe needs only
the 200, so a healthcheck is unaffected and a wrong bearer is still a 200 rather than a 401. With
no `LAYA_API_KEY` set, every caller gets the full payload shown here.

```json
{"status": "ok", "loaded": ["multimodal"], "revisions": {"multimodal": "..."},
 "device": "cuda", "device_is_preference": false,
 "checkpoint_devices": {"multimodal": "cuda"},
 "cpu_fallbacks": {"multimodal": {"count": 0, "last_reason": null}}}
```

The handler reads the resident checkpoint list once per probe. Every key in `revisions`,
`checkpoint_devices` and `cpu_fallbacks` belongs to that list, even if active checkpoints
change while the probe is reading details.

With idle unloading enabled, authenticated health responses also include `idle_unload_seconds`
(the configured window) and `idle_seconds` (time since the last inference request or completion).
Health probes and routing snapshots do not reset that clock. An empty `loaded` list is normal
after an idle unload.

- `status` is `ok` whenever the process answers at all. It says nothing about the checkpoints.
- `loaded` lists the checkpoints resident in memory. It is empty until a request builds one, which is
  what `LAYA_PRELOAD=0` leaves the process doing.
- `revisions` is the artifact revision each resident checkpoint was loaded from, keyed by the same
  names as `loaded`, so a deployment can confirm what it is actually serving.
- `device` reports the device of a resident checkpoint. With no checkpoint loaded, it
  reports the configured preference. Use `LAYA_DEVICE=auto` to select an available device.
  An explicitly requested CUDA device must be available when the native checkpoint loads.
- `device_is_preference` is `true` while the service is reporting a preference and
  `false` when it can report a resident checkpoint's device.
- `checkpoint_devices` gives the measurement per checkpoint, keyed by the names in `loaded`;
  `device` is the first of those values.
- `cpu_fallbacks` exposes retry counters from backends that report them. The native
  multimodal backend reports a count of zero and a null reason.

### `POST /v1/route`

Inspect the deployed Router's checkpoint selection without requesting inference. This is useful
when an application's local routing configuration differs from the service's. MCP remote routing
still runs locally; it does not call this endpoint.

```bash
curl -s localhost:8000/v1/route -H 'content-type: application/json' -d '{
  "state": {"message": "Turn lights off"},
  "questions": {},
  "explain": true
}'
```

With the default fallback model, this returns:

```json
{"model": "multimodal", "repo": "ZeeoRe/jev-multimodal-qwen3.5-4b",
 "reason": "default native checkpoint",
 "diagnostic": {"stage": "whole_state", "reason": "insufficient_words", "source": null}}
```

`state` and `questions` are required, with the same shape and size limits as prediction. An empty
questions object is allowed. This is a routing snapshot, not a complete inference-request validator:
a successful route does not certify that every question will pass inference-time validation.

The optional routing controls are `model`, `task`, `lang` and `lang_guess`, with the same
[model aliases, registry and override semantics](#post-v1systemone) as prediction. Omitted controls
(and `null` routing overrides) leave deployment settings in charge. `explain` defaults to `false`;
only JSON booleans are accepted. Strings, numbers and `null` return `422` naming `explain` before
routing. Unknown fields are ignored, as on the prediction endpoints, but prediction-only controls
`max_len`, `head_max_len`, `min_confidence`, `batch_size`, `sort_by_length`, `diagnostics` and `states`
are refused with `422`, including when their value is `null`. The same applies to `hooks`,
`on_route`, `on_predict_start`, `on_predict_end`, `hooks_raise` and `hooks_timeout`: hook policy
belongs to the operator.

The default response contains only `model`, `repo` and `reason`. With `explain: true`, it also
contains `diagnostic`, read from the final decision **after** `on_route`; no detector is run a
second time. It is `null` when that decision carries no diagnostic. Built-in diagnostics contain
`stage`, `reason` and `source`, preserving `source: null` when no source is available. The full
`detection` mapping, including `mixed_segment` containing verbatim input, is never exported.
Built-in diagnostic metadata does not include caller values, but `source.path` may contain
caller-chosen field names. Hook-provided diagnostics remain operator-controlled. The routing
`reason` can include input text, so the response as a whole is **not text-free**.

Authentication, admission, body-read timeout and request limits are shared with prediction.
Routing runs behind the same gate on the same worker, so it can wait behind a forward pass;
use `/health` for liveness. The endpoint does not call prediction or load a checkpoint. Startup
preload is unchanged, and operator-installed hooks still run and may have side effects.
Cancellation of an HTTP request or a hook timeout does not forcibly stop code already running.
Routing does not reset the inference idle deadline on success, failure or cancellation, though
queued/running work can delay unloading. The result describes routing **now**, not a guarantee
about a later prediction if configuration, hooks or input change.

An injected legacy router without the `explain` parameter still supports omitted/false requests;
`explain: true` returns a clear `422`, without silently retrying. As with prediction, a `ValueError`
returns `422` with its message, including one raised by an operator hook. Other unexpected errors
are logged server-side and return `500` with `routing failed`.

#### Try a configuration mismatch locally

From a checkout, run the complete example without downloading checkpoints or starting a server:

```bash
python -m pip install -e ".[serve]" httpx
python examples/http_route.py
```

The local Router uses `multimodal`, while the injected server Router defaults to a registered
`support` checkpoint. The example checks both responses, an explicit checkpoint pin and
the empty resident model lists.

## Batch and media requests

`POST /v1/systemone/batch` accepts an array of `states` and one shared `questions` object.
It returns `results` in the input order and sums the token counts in `total_usage`.
Set `batch_size: 4` to let Qwen3.5 candidate checkpoints share backbone calls across text states.
Use `POST /v1/multimodal` for an inline image, audio or video file. Supply optional text or JSON
context in `state`, alongside the file. The 2 MiB body limit includes the base64 data.
Pass `model` to select a deployed model such as
`jev-mm-gemma-e2b` for audio. Named PNG and JPEG assets for text or single-box decisions use
`POST /v1/systemone`.
[Python, TypeScript and curl examples](multimodal-clients.md)

## Configuration

Everything is environment variables, so one image serves a laptop dev run and a systemd unit.

| env var | meaning | default |
|---|---|---|
| `LAYA_HOST` | bind address | `0.0.0.0` |
| `LAYA_PORT` | bind port | `8000` |
| `LAYA_ROOT_PATH` | public URL prefix when served behind a reverse proxy | empty |
| `LAYA_DEVICE` | torch device for every checkpoint | auto |
| `LAYA_MULTIMODAL_MODEL` | trained native checkpoint directory or Hub ID when a serving profile is absent | released Qwen3.5-4B |
| `LAYA_SERVE_CONFIG` | JSON file mapping short API model names to checkpoint sources | unset |
| `LAYA_PRELOAD` | build the checkpoints at startup, not lazily | `1` |
| `LAYA_MODELS` | comma-separated checkpoint names to preload | registered checkpoints, or only `multimodal` when `LAYA_MULTIMODAL_MODEL` is set |
| `LAYA_THREADS` | cap torch intra-op threads on CPU; keep it <= physical cores -- oversubscribing logical cores is a large regression | torch default |
| `LAYA_IDLE_UNLOAD_SECONDS` | unload resident checkpoints after this many idle seconds; the next request loads its checkpoint again. Zero disables unloading | `0` |
| `LAYA_MAX_LOADED` | checkpoints kept resident at once; a cap below what routing chooses rebuilds one per switch, and `preload()` raises it to hold whatever it builds | `2` |
| `LAYA_MAX_TOKEN_BUDGET` | server-side ceiling on the per-request `max_len` and `head_max_len` overrides; a larger value is a `422`. Unparseable or non-positive input logs a warning and falls back | `8192` |
| `LAYA_DEFAULT_MODEL` | default registered checkpoint. `default` resolves to `multimodal` | `multimodal` |
| `LAYA_EXTRA_MODELS` | JSON object mapping names to local native checkpoint directories or Hub repo IDs | empty |
| `LAYA_API_KEY` | require `Authorization: Bearer <key>` on prediction and routing, restrict health details, and disable `/docs`, `/redoc` and `/openapi.json` | none |
| `LAYA_LOG_LEVEL` | uvicorn log level | `info` |
| `LAYA_MAX_CONCURRENT` | simultaneous admitted requests. Excess System One requests get `529`, other endpoints get `503` | `16` |
| `LAYA_BODY_READ_TIMEOUT` | seconds a request may spend delivering its body before the server answers `408` and releases the admission slot it was holding. Unparseable, non-positive or infinite input falls back | `10` |
| `LAYA_MAX_BATCH_TOKENS` | tokens one `/v1/systemone/batch` FORWARD PASS may collate (`states` x questions x row width); a larger batch is split into several passes, not refused | `131072` |
| `LAYA_JEV_STRICT` | System One responses have no per-answer `action` / `answer_confidence`. Set to `0` for extended Laya text responses. Public model names and TypeSafe headers select the System One format | `1` for single requests, `0` for batch |
| `LAYA_TOURNAMENT_GROUP` | split large choices on the local text and batch extensions into groups of 2 to 100. See [Large choices](#large-choices-with-laya_tournament_group) | `0` |

For a deployment published under a prefix such as `/laya`, set `LAYA_ROOT_PATH=/laya`.
FastAPI uses it when generating OpenAPI and Swagger UI URLs. Configure the reverse proxy to
strip `/laya` before forwarding requests to Laya; the app's routes remain `/health` and
`/v1/systemone`, `/v1/systemone/batch` and `/v1/route` internally.

For containers, including CUDA and ARM64 images, see [Docker quickstart](docker.md).

For bursty local use, set `LAYA_IDLE_UNLOAD_SECONDS=300`. Inference and unload run on the same
worker, and the idle window starts again when a single or batch forward pass finishes, including
failed requests. The next prediction pays a cold load. Unloading releases model references and
device caches, including Metal; the process allocator may retain RAM pages, so process RSS need
not fall by the size of the checkpoint.

## Limits

| Limit | Value |
| --- | --- |
| TypeSafe request body | 32 MiB, both compressed and decoded |
| Local JSON extensions | 2 MiB |
| Individual System One image file | 16 MiB |
| Serialized text state on local extensions | 50,000 characters |
| Questions per local extension request | 64 |
| States per batch | 64 |
| Choice options per question | TypeSafe allows 255, subject to the readout's capacity. Local text extensions default to 100 |
| Score levels per question | TypeSafe allows 10. Local text extensions allow 32 |
| Total answer options on local extensions | 512 |
| Concurrent admitted requests | `LAYA_MAX_CONCURRENT`, default 16 |

TypeSafe requests accept UTF-8 JSON and one `gzip`, `x-gzip`, or `zstd` compression layer.
The zstd window is limited to 8 MiB. Finite numbers and up to 64 nested levels are allowed
in state, instructions and criteria.

The TypeSafe caps are 32,768 tokens per question and 65,536 per request. This runtime counts
actual processed tokens across questions. `TypeSafe-Danger-Zone-Long-Context: true` raises
the protocol caps to 262,144 and uses an explicitly configured `LAYA_MAX_TOKEN_BUDGET` if
present. The actual backbone and deployment budgets apply in either mode. An over-budget
TypeSafe request returns `400` with `detail.type: "max_tokens_exceeded"`.
[TypeSafe errors](https://docs.typesafe.ai/api/errors) · [TypeSafe context limits](https://docs.typesafe.ai/models#context-length)

`LAYA_MAX_BATCH_TOKENS` guides the HTTP batch chunk size. The native agent prepares each
state and packs compatible questions within its own token budget.
[Native model inputs](multimodal.md#local-prediction)

## Errors

| status | when | body `detail` |
|---|---|---|
| `400` | body is not valid JSON, not an object, has no `questions`, `state` is missing or `null`, `questions` is not an object, or a string anywhere in the body holds an unpaired `\udXXX` surrogate escape | what is wrong |
| `401` | `LAYA_API_KEY` is set and the bearer token is missing or wrong | `invalid or missing bearer token` |
| `408` | request body arrived after the configured read deadline | request body read timed out |
| `413` | any limit above | which limit and by how much |
| `415` | unsupported or stacked content encodings | the accepted compression rule |
| `422` | invalid fields, questions or controls | TypeSafe requests receive a list of `loc`, `msg` and `type` objects. Local extensions include a validation message |
| `500` | inference failed for any other reason | `inference failed` -- always this string, so paths, weights and memory state never leak; the cause is in the server log |
| `503` | a local extension is overloaded or its native checkpoint is unavailable | check the deployment or retry |
| `529` | the System One admission limit is reached | `server busy, try again later` with `Retry-After` |

The unpaired-surrogate `400` is the one that looks unusual. `\udXXX` with no pair is legal JSON, but
the character it names cannot be UTF-8 encoded, so the tokenizer raises `TypeError` on it -- the
caller's own string arriving as a server fault, with a traceback per request. Both decision routes
therefore walk the parsed body for lone surrogates and refuse one before it reaches inference. The
walk runs after the size checks, so an oversized body is still refused first and the character and
question limits bound what it can reach. A *paired* surrogate is one ordinary astral character by
the time the parser is done, so an emoji in a state is unaffected.

Over-cap load is refused, not queued: clients holding an admission slot while streaming a slow body
cannot starve `/health`, and a retry can take the slot a refused client left.

## Concurrency model

Admission for decision requests begins before the server reads the body. `LAYA_MAX_CONCURRENT`
bounds the number of those requests the server accepts at once. Reading the body has its own
deadline, controlled by `LAYA_BODY_READ_TIMEOUT` (default 10 seconds). On expiry the server
returns `408` and releases the admission slot.

Completed bodies can enter the single-worker inference queue. Forward passes run on that
worker, so the event loop can serve health probes while inference is running. A forward pass
that already started can finish after the client cancels its request.
