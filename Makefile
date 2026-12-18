# The gate, in one place.
#
# Every rule here is a rule CI runs. `make fmt` writes, `make fmt-check` verifies, and
# `make ci` is exactly what a pull request has to pass. A developer who runs the same
# command as the gate cannot be surprised by it.
#
# Three rulers, all pinned on purpose:
#
#   - rustfmt comes from `rust-toolchain.toml`, so it moves only in a commit that says so.
#   - prettier is pinned exactly in `package.json`/`package-lock.json`. A floating
#     formatter reformats files nobody touched, and the commit that goes red is the one
#     that added something else.
#   - cargo-deny is not pinned: it reads the resolved lockfile, so the answer it gives
#     depends on the dependencies, not on its own version. `make setup` installs it.

SHELL := $(shell command -v bash 2>/dev/null || echo /bin/sh)

PRETTIER := node_modules/.bin/prettier
PRETTIER_GLOBS := "**/*.md" "**/*.json" "**/*.yml" "**/*.yaml"
PRETTIER_FLAGS := --no-error-on-unmatched-pattern

# Warnings are errors everywhere, including the ones rustc emits and clippy does not.
export RUSTFLAGS := -D warnings
export RUSTDOCFLAGS := -D warnings

.DEFAULT_GOAL := help

.PHONY: help fmt fmt-check fmt-rust fmt-docs lint test bench doc platform-lint-doc deny package msrv examples msrv-toolchain ci setup

help:
	@echo "make fmt        write formatting (Rust, then documents)"
	@echo "make fmt-check  verify formatting without writing"
	@echo "make lint       clippy, warnings as errors"
	@echo "make test       the test suite, with and without every feature"
	@echo "make doc        rustdoc, warnings as errors (broken links fail)"
	@echo "make deny       licenses, advisories, banned crates"
	@echo "make package    the tarball a registry would receive, built and verified"
	@echo "make msrv       the suite on the compiler `rust-version` promises"
	@echo "make examples   the examples that need neither a key nor a network"
	@echo "make platform-lint-doc  lint and document platform-gated hosts on this platform"
	@echo "make ci         everything a pull request must pass"
	@echo "make setup      install the tools these rules need"

# Everything a pull request must pass.
ci: fmt-check lint test doc deny package msrv examples

# Format everything: sources, then documents.
fmt: fmt-rust fmt-docs

# Verify without writing. Rust first, because it is the faster failure to read.
fmt-check: $(PRETTIER)
	cargo fmt --all --check
	@$(PRETTIER) --check $(PRETTIER_FLAGS) $(PRETTIER_GLOBS)

fmt-rust:
	cargo fmt --all

fmt-docs: $(PRETTIER)
	@$(PRETTIER) --write $(PRETTIER_FLAGS) $(PRETTIER_GLOBS) --log-level warn

# No features first: a lint that only fires without the implementations, or only with them, is a lint
# about the feature set rather than about the code. The runs with one feature are the ones no other
# covers: `--no-default-features` and `--all-features` both leave each host, driver, `mcp` and
# `router-lua` either off or in company, and a feature that no run compiles alone is a feature nobody
# knows is broken. `sandbox-remote` and `sandbox-serve` get a run each for the same reason: they are
# the two halves of one wire, and every other run compiles them together or not at all. The drivers
# and `skill-directory` get their own runs because `--all-features` would hide a missing dependency
# or cfg in a single driver. The last two are telemetry and the Lua policy: a macro layer that
# forwards to `tracing` when it is on and to nothing when it is not has two shapes, and the Lua
# policy is the one feature that compiles a VM the core does not carry.
lint:
	cargo clippy --all-targets --no-default-features -- -D warnings
	cargo clippy --all-targets --all-features -- -D warnings
	cargo clippy --all-targets --no-default-features --features sandbox-local -- -D warnings
	cargo clippy --all-targets --no-default-features --features sandbox-bwrap -- -D warnings
	cargo clippy --all-targets --no-default-features --features sandbox-seatbelt -- -D warnings
	cargo clippy --all-targets --no-default-features --features sandbox-remote -- -D warnings
	cargo clippy --all-targets --no-default-features --features sandbox-serve -- -D warnings
	cargo clippy --all-targets --no-default-features --features mcp -- -D warnings
	cargo clippy --all-targets --no-default-features --features tracing -- -D warnings
	cargo clippy --all-targets --no-default-features --features router-lua -- -D warnings
	cargo clippy --all-targets --no-default-features --features openai -- -D warnings
	cargo clippy --all-targets --no-default-features --features anthropic -- -D warnings
	cargo clippy --all-targets --no-default-features --features dashscope -- -D warnings
	cargo clippy --all-targets --no-default-features --features minimax -- -D warnings
	cargo clippy --all-targets --no-default-features --features skill-directory -- -D warnings

# Twice, on purpose: the first run is what proves the core stands alone, and it is the run that a
# gate over the full feature set would not make. A core module that reached for a feature-gated
# dependency compiles with every feature on and fails here. The runs after those are each host
# alone, then each half of the wire on its own, then the MCP source, the macro layer, the Lua
# policy, each driver and the skill directory alone, for the reason `lint` gives.
test:
	cargo test --no-default-features
	cargo test --all-features
	cargo test --no-default-features --features sandbox-local
	cargo test --no-default-features --features sandbox-bwrap
	cargo test --no-default-features --features sandbox-seatbelt
	cargo test --no-default-features --features sandbox-remote
	cargo test --no-default-features --features sandbox-serve
	cargo test --no-default-features --features mcp
	cargo test --no-default-features --features tracing
	cargo test --no-default-features --features router-lua
	cargo test --no-default-features --features openai
	cargo test --no-default-features --features anthropic
	cargo test --no-default-features --features dashscope
	cargo test --no-default-features --features minimax
	cargo test --no-default-features --features skill-directory

# Twice, for the same reason as the tests: a broken intra-doc link or a missing document is a property
# of one feature set, and the core's set is the one that has to stand alone. A link to a gated module
# resolves only in the set that has it, which is what the runs with one feature are for — including the
# two halves of the wire, each documented without the other, and the Lua policy documented with the
# VM the core build does not compile.
# Not part of `ci`: a benchmark measures the machine it runs on, and a gate that failed on a
# busy runner would be a gate nobody trusted. Run it when a change touches a measured path.
bench:
	cargo bench --bench tool
	cargo bench --bench registry
	cargo bench --bench router
	cargo bench --features skill-directory --bench skill
	cargo bench --features openai --bench openai
	cargo bench --features anthropic --bench anthropic
	cargo bench --features sandbox-local --bench log
	cargo bench --no-default-features --features sandbox-local,sandbox-remote,sandbox-serve --bench remote
	cargo bench --no-default-features --features sandbox-remote --bench proto
	cargo bench --features mcp --bench mcp
	# Each host is compiled for one platform, so each gets its own row: a build without the feature
	# prints which one it needed rather than measuring nothing silently.
	cargo bench --features sandbox-local --bench hosts -- --host=local
	cargo bench --features sandbox-bwrap --bench hosts -- --host=bwrap
	cargo bench --features sandbox-seatbelt --bench hosts -- --host=seatbelt
	cargo bench --features sandbox-bwrap --bench proxy

doc:
	cargo doc --no-deps --no-default-features
	cargo doc --no-deps --all-features
	cargo doc --no-deps --no-default-features --features sandbox-local
	cargo doc --no-deps --no-default-features --features sandbox-bwrap
	cargo doc --no-deps --no-default-features --features sandbox-seatbelt
	cargo doc --no-deps --no-default-features --features sandbox-remote
	cargo doc --no-deps --no-default-features --features sandbox-serve
	cargo doc --no-deps --no-default-features --features mcp
	cargo doc --no-deps --no-default-features --features tracing
	cargo doc --no-deps --no-default-features --features router-lua
	cargo doc --no-deps --no-default-features --features openai
	cargo doc --no-deps --no-default-features --features anthropic
	cargo doc --no-deps --no-default-features --features dashscope
	cargo doc --no-deps --no-default-features --features minimax
	cargo doc --no-deps --no-default-features --features skill-directory

# The gate's lint and doc rules run on Linux, where the macOS Seatbelt host is compiled out. The CI
# test job runs this target on macOS so that host's code, docs and cfg-gated paths are checked where
# they exist.
platform-lint-doc:
	cargo clippy --all-targets --all-features -- -D warnings
	cargo clippy --all-targets --no-default-features --features sandbox-seatbelt -- -D warnings
	cargo doc --no-deps --all-features
	cargo doc --no-deps --no-default-features --features sandbox-seatbelt

# Licenses, advisories and duplicate crates. The configuration is `deny.toml`, which
# states what this crate will ship rather than what it happens to resolve today.
deny:
	@command -v cargo-deny >/dev/null || { \
		echo "cargo-deny is not installed. Run: make setup"; exit 1; }
	cargo deny check

# The tarball a registry would receive, packaged and compiled. `--allow-dirty` on purpose: what is being
# checked is the package, not the state of the working tree, and a gate that fails because a file is
# uncommitted is a gate about git rather than about the crate.
package:
	cargo publish --dry-run --locked --allow-dirty

# `rust-version` is a promise to anyone on an older compiler, and nothing else in this file checks it: a
# gate that only ever runs the pinned toolchain cannot tell whether the promise still holds. The number is
# read from the manifest so it exists once.
MSRV := $(shell sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml)

msrv:
	@test -n "$(MSRV)" || { echo "Cargo.toml names no rust-version"; exit 1; }
	@rustup toolchain list | grep -q "^$(MSRV)" || { \
		echo "the $(MSRV) toolchain is not installed. Run: make setup"; exit 1; }
	cargo +$(MSRV) test --no-default-features
	cargo +$(MSRV) test --all-features

# The examples that need neither a key nor a network. `openai`, `anthropic` and `mcp` are built by
# `make lint` and run by hand: a live key and an npm package are not a gate's business. These four
# run in the gate because an example that compiles and panics is still a broken example.
examples:
	cargo run -q --example tools
	cargo run -q --example router
	cargo run -q --example skills --features skill-directory
	cargo run -q --example persona --features sandbox-local,skill-directory

# The compiler the rule above needs, installed. Idempotent, so a workflow can call it unconditionally.
msrv-toolchain:
	@test -n "$(MSRV)" || { echo "Cargo.toml names no rust-version"; exit 1; }
	rustup toolchain install $(MSRV) --profile minimal

# The tools the rules above need. `npm ci` installs exactly the lockfile and never edits it,
# which is what a gate wants; `--locked` keeps cargo-deny's own dependency resolution fixed.
setup: $(PRETTIER)
	@command -v cargo-deny >/dev/null || cargo install cargo-deny --locked
	@$(MAKE) --no-print-directory msrv-toolchain

$(PRETTIER): package.json package-lock.json
	@echo "installing prettier from package-lock.json (npm ci)…"
	@npm ci --silent --no-audit --no-fund
