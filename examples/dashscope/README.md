# dashscope

One example for the `dashscope` feature, run by hand against a live key.

```bash
DASHSCOPE_API_KEY=<key> cargo run --example dashscope --features dashscope
```

It is an example, not a test: it costs money, so nothing in `make ci` runs it. What the suite checks
is that it still compiles — `make lint` builds every example target in both feature sets, and
`make ci` packages it, so a change that breaks the example fails the gate without spending a cent.

## `main.rs`: each call reported on its own

A text turn with typed sampling options; the tool round trip (take the call, build the result, send
it back); a stream whose fragments are printed and whose assembled answer is read at the end; a native
`n = 2` call, which is the one thing the canonical `GenerateResponse` cannot carry; and a multimodal
turn whose picture is inline base64, so the data-URI path is exercised without a second network call.

It then exercises the other native operations: text embeddings with a requested width and dense
output, a synchronous image, Qwen-TTS, and — when `DASHSCOPE_ASR_AUDIO_URL` names a short clip — a
transcription.

One call failing does not stop the rest. A model the account has not opened, a region whose host the
credential cannot reach, or a model that does not take pictures prints its own error and the next
call still runs.

## Environment

| Variable                     | What it changes                                                                           |
| ---------------------------- | ----------------------------------------------------------------------------------------- |
| `DASHSCOPE_API_KEY`          | The credential; the example prints a usage line and stops when it is absent.              |
| `DASHSCOPE_ENDPOINT`         | A complete native `/api/v1` prefix, for a gateway. It wins over the region and workspace. |
| `DASHSCOPE_REGION`           | `beijing` (the default), `singapore`, `us-east-1`, `hongkong`, `frankfurt` or `tokyo`.    |
| `DASHSCOPE_WORKSPACE`        | A workspace, which selects the workspace host unless `DASHSCOPE_ENDPOINT` is set.         |
| `DASHSCOPE_MODEL`            | The conversation model; defaults to `qwen3-vl-plus`.                                      |
| `DASHSCOPE_MULTIMODAL_MODEL` | The multimodal model; defaults to `qwen3-vl-plus`.                                        |
| `DASHSCOPE_EMBEDDING_MODEL`  | The embedding model; defaults to `text-embedding-v4`.                                     |
| `DASHSCOPE_IMAGE_MODEL`      | The image model; defaults to `qwen-image-plus`.                                           |
| `DASHSCOPE_TTS_MODEL`        | The Qwen-TTS model; defaults to `qwen3-tts-flash`.                                        |
| `DASHSCOPE_TTS_VOICE`        | The Qwen-TTS voice; defaults to `Cherry`.                                                 |
| `DASHSCOPE_ASR_MODEL`        | The transcription model; defaults to `qwen3-asr-flash`.                                   |
| `DASHSCOPE_ASR_AUDIO_URL`    | A short audio URL; ASR is skipped when it is absent.                                      |

The region, workspace and endpoint are one fact about the host rather than a knob on each call, which
is why they configure `Endpoint` and not `GenerationOptions`. A bare model name gets the `dashscope/`
half added; a name that already carries a vendor is used as written.

Every conversation call — text-only or media — uses the native multimodal-generation resource.
`DASHSCOPE_MODEL` therefore defaults to `qwen3-vl-plus`, a documented multimodal-generation model.
Model IDs that only serve the separate text-generation resource are outside this driver's scope.
