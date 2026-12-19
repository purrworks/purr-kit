//! What a tool index costs, at the sizes a catalogue actually has.
//!
//! A plain `main` rather than a criterion harness, for the reason `benches/skill.rs` gives: two numbers
//! decide whether this is acceptable — what a build costs and what a query costs — and a dependency for
//! printing them would be the largest thing in the crate.
//!
//! Run with `cargo bench --bench tool`.
//!
//! The rows are not independent, and the subtractions are the content:
//!
//! - `build` is `search::Bm25::new` over every definition. `tool::Lexical` holds nothing, so every
//!   search row pays it: the index is rebuilt from the slice the call was handed. That is the shape of a
//!   ranker that cannot serve a catalogue it was not given — it adds no staleness of its own, and it
//!   also cannot tell whether the slice is current — so the row is here to be read and paid rather than
//!   skipped. `search − build` is the rank plus the clone of the matches, which is the part a cached
//!   index would still pay.
//! - `clone` is the other half of the per-query cost, and the search row cannot show it: the documented
//!   path is `Registry::definitions()` → index, and `definitions()` deep-clones every definition — a
//!   `String` description and a `serde_json::Value` schema — on every call, while the search row is
//!   handed `&tools`. A caller that clones once and searches many times pays this once; one that calls
//!   `definitions()` per query pays it per query.
//! - the query is two words, `project documents`. `documents` is in every description, so its document
//!   frequency is `N` and its inverse document frequency is at its smallest; `project` is in none of
//!   them, so it contributes nothing. The row ranks the whole catalogue — the most expensive query shape
//!   rather than a selective one.
//!
//! Numbers belong in a pull request, not in this file: a benchmark measures the machine it runs on.

#![expect(
    clippy::expect_used,
    reason = "a benchmark that cannot build its fixture has no number to report"
)]

use std::hint::black_box;
use std::time::{Duration, Instant};

use purr_kit::message::{ToolDefinition, ToolName};
use purr_kit::search::{Bm25, Document, Query};
use purr_kit::tool::{Lexical, ToolIndex};

/// Eight words, one per tool by index, so a query can select a fraction of the catalogue.
const CATEGORIES: [&str; 8] = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
];

/// The two-word query every search row asks.
const QUERY: &str = "project documents";

/// A catalogue shaped like a real one: a name a caller types, and one sentence about what it does.
fn catalogue(size: usize) -> Vec<ToolDefinition> {
    (0..size)
        .map(|index| ToolDefinition {
            name: ToolName::new(format!("tool-{index:04}")).expect("a tool name"),
            description: format!(
                "Does thing {index} with documents and tables for {}",
                CATEGORIES[index % CATEGORIES.len()]
            ),
            input_schema: serde_json::json!({"type": "object"}),
        })
        .collect()
}

/// The same catalogue as the ranker reads it, so the build row measures the build alone.
fn documents(tools: &[ToolDefinition]) -> Vec<Document<'_>> {
    tools
        .iter()
        .map(|definition| Document {
            name: definition.name.as_str(),
            description: &definition.description,
        })
        .collect()
}

/// The median of a few runs: a single sample on a shared machine measures the machine.
fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort();
    samples[samples.len() / 2]
}

fn time<T>(runs: usize, mut work: impl FnMut() -> T) -> Duration {
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        black_box(work());
        samples.push(start.elapsed());
    }
    median(samples)
}

fn report(label: &str, elapsed: Duration) {
    let micros = elapsed.as_secs_f64() * 1e6;
    println!("{label:<46} {micros:>10.1} µs");
}

fn main() {
    let runtime = tokio::runtime::Runtime::new().expect("a benchmark runtime");
    for size in [10, 100, 1000] {
        let tools = catalogue(size);
        let documents = documents(&tools);

        report(
            &format!("build the index, {size} tools"),
            time(50, || Bm25::new(documents.iter().copied())),
        );
        report(
            &format!("clone the definitions, {size} tools"),
            time(50, || tools.clone()),
        );
        report(
            &format!("search two words, {size} tools"),
            time(50, || {
                runtime
                    .block_on(Lexical::new().search(Query::new(QUERY), &tools))
                    .expect("search")
            }),
        );
    }
}
