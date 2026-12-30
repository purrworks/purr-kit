# minimax

One example for the `minimax` feature, run by hand against a live key.

```bash
MINIMAX_API_KEY=<key> cargo run --example minimax --features minimax
```

It is an example, not a test: it spends money, so nothing in `make ci` runs it. What the suite checks
is that it still compiles — `make lint` builds every example target in both feature sets, and
`make ci` packages it, so a change that breaks the example fails the gate without spending a cent.

## `main.rs`: four calls, each reported on its own

A whole H3 image with explicit dimensions and a JPEG output; a streamed image whose parts arrive in
completion order and are reordered by `image_index`; a whole speech clip with sentence subtitles; and
a streamed speech clip with `word_streaming` subtitles, whose chunks carry the cumulative segment so
the final answer replaces rather than appends. `report_speech` counts inline subtitles from
`Part::Audio.subtitles` and prints the whole call's `subtitle_file` URL from `Part::File`; the
extra_info `Part::Data` sidecar is not read as a subtitle source.

One call failing does not stop the rest. A model the account has not opened, a region whose host the
credential cannot reach, or a voice that is not in the account prints its own error and the next call
still runs.

## Environment

| Variable               | What it changes                                                                                  |
| ---------------------- | ------------------------------------------------------------------------------------------------ |
| `MINIMAX_API_KEY`      | The credential; the example prints a usage line and stops when it is absent.                     |
| `MINIMAX_ENDPOINT`     | A complete base URL, for a gateway or the `api-uw.minimax.io` TTS host. It wins over the region. |
| `MINIMAX_REGION`       | `international` (the default) or `china`.                                                        |
| `MINIMAX_IMAGE_MODEL`  | The image model; defaults to `MiniMax-H3-Image`.                                                 |
| `MINIMAX_SPEECH_MODEL` | The speech model; defaults to `speech-2.8-hd`.                                                   |
| `MINIMAX_VOICE`        | The speech voice; defaults to `English_Graceful_Lady`.                                           |

The endpoint is one fact about the host rather than a knob on each call, which is why it configures
`Endpoint` and not the options. A bare model name gets the `minimax/` half added; a name that already
carries a vendor is used as written.

H3 generation waits up to 600 seconds on the server, and the endpoint is not idempotent: a timed-out
request may still generate and charge. The example therefore sets a 600-second deadline and does not
retry. This driver never downloads an image, an audio clip or a subtitle file; a URL in an answer is
for the caller to fetch.
