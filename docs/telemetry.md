# The telemetry layer

<p align="center">
  <a href="telemetry.md">English</a> ·
  <a href="CN/telemetry.md">简体中文</a>
</p>

Which facts this crate emits as events, and the three rules that decide what may be
one.

## Telemetry

An event exists for the one thing a return value cannot carry. `Refresh` reports what a refresh
changed, so there is no event for "three tools were added"; `Usage` reports what a call cost, so there
is no event for tokens; `Error::retry_after_millis` reports a host's delay, so there is no event for
it. What is left is the work nothing returns a value for:

- **A duration.** How long a model call, a listing, a tool call or a catalogue read took.
- **What crossed a wire.** The status, the byte count and the frame count of an answer.
- **A decision made before dispatch.** `driver.route`: which endpoint an option set selected, and for
  which model. It decides what a call costs, and no field of the answer names it.
- **Work that succeeded invisibly.** An MCP connection replaced and re-handshaken; output the log
  dropped to stay under its cap; a pump stopped by a reader that gave up on a tail; a session pruned
  from the table.

Three rules outrank convenience. Two of them are checked by a test rather than remembered:

1. **A fact a return value can carry is returned, not logged.** An event that repeats a returned value
   is a second copy of one fact, and the copy drifts.
2. **Nothing private is a field.** No request or response header, no body, no tool argument, no
   `EnvPolicy::inject` value, no `SessionSpec::argv`. A field is one of this crate's own value types,
   an enum, a number, a boolean, a duration or a byte count — and a secret cannot be spelled as one.
   `tests/telemetry.rs` drives the three paths that hold one (a credential in a header, a model's tool
   arguments, a session's environment and argv) and fails if the value appears in any captured event.
3. **There is no `error!`.** A failure a caller must handle is an `Err`; a failure logged instead is
   one nobody reads. `tests/no_error_level.rs` reads `src/` and fails on the call, so the rule is
   mechanical rather than aspirational.

The layer is `src/tracing.rs`: two macros, `event!` and `span!`. With the `tracing` feature on they
forward to `::tracing` — absolute, because the module is named after the crate — and with it off they
emit no event, hand back a disabled span value, evaluate none of their field or parent expressions
(which are still type-checked) and read no clock. Spans are `info_span!` values created where the work
starts rather than by `#[instrument]`: the attribute macro would put a procedural macro in every
build, and a hand-written span can carry a field the driver already computed.
