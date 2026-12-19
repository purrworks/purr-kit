# router

A router over two scripted providers: mixed providers, target aliases, per-provider options and an
application-owned fallback.

```sh
cargo run --example router
```

It needs no key, no network and no feature: both providers are scripts, and the router, targets and
options are values.

## What a reader is meant to copy from it

**One request can carry several providers' options.** `Options` is keyed by `ProviderOptions::ID`,
so the example inserts both `PrimaryOptions` and `BackupOptions` into one `ModelRequest`. The
router checks every option name against its candidate targets, then projects the request's options
to the selected provider's accepted set. The primary sees only `example/primary`; the backup sees
only `example/backup`.

**Targets are the routing vocabulary.** Providers are registered under names (`primary`, `backup`),
and targets add an alias, model reference, description, capabilities, limits and lifecycle. A hint
naming a target selects that target; BM25 can rank by name and description when no exact alias
matches. The example's `ChatPolicy` chooses the operation a generation call requires, picking the
exact alias when it is eligible and the first eligible candidate otherwise. A target's model
reference must be the canonical reference its provider returns: the router refuses a response that
names another model.

**Fallback belongs to the application.** The primary script fails on its second call. The example
keeps the original request intact and uses `Provider::project_options(Operation::Chat, ...)` to
project the same request's options for the backup provider before calling it directly. A caller can
equally re-route to another target through the router; either way the other provider's options do
not have to be rebuilt per attempt.

**Unknown option names are not silently dropped.** If a request carries an option name no candidate
target accepts, the router refuses it as `Invalid` at `options.<id>` before dispatch. A provider
with no matching options is still allowed: its projected set is empty and the driver uses its own
defaults.
