//! What dispatching a batch of calls costs, once the tools are assembled.
//!
//! `benches/tool.rs` measures the index over a catalogue. This measures the other half of the same
//! seam: `Registry::call_batch`, which for every call narrows the binding to what that tool declared,
//! looks the tool up by name and awaits it. With a tool that answers instantly the row is that
//! overhead alone, which is what a caller pays on top of the work its tools actually do.
//!
//! Two sizes: the batch, and the catalogue it is looked up in. A batch of one against a hundred
//! registered tools is the per-call cost; a batch of a hundred against a hundred is the cost a model
//! returning many calls in one turn pays.
//!
//! Run with `cargo bench --bench registry`.

#![expect(
    clippy::expect_used,
    reason = "a benchmark that cannot build its fixture has no number to report"
)]

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use purr_kit::error::Result;
use purr_kit::message::{Content, ToolArguments, ToolCall, ToolDefinition, ToolName};
use purr_kit::tool::{Binding, CapSet, Registry, Tool};
use serde_json::json;

/// A tool that answers without doing anything, so the row is dispatch rather than work.
struct Answer {
    name: ToolName,
}

#[async_trait]
impl Tool for Answer {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: "Answer immediately.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"]
            }),
        }
    }

    async fn execute(&self, _binding: Binding<'_>, arguments: &ToolArguments) -> Result<Content> {
        let value: String = arguments.decode()?;
        Ok(Content::text(value))
    }
}

fn median(mut samples: Vec<Duration>) -> Duration {
    samples.sort();
    samples[samples.len() / 2]
}

fn time_rows(runs: usize, mut work: impl FnMut()) -> Duration {
    let mut samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        work();
        samples.push(start.elapsed());
    }
    median(samples)
}

fn report(label: &str, elapsed: Duration) {
    println!("{label:<46} {:>10.1} µs", elapsed.as_secs_f64() * 1e6);
}

/// A registry of `tools` tools, and `calls` calls cycling over them.
fn fixture(tools: usize, calls: usize) -> (Registry, Vec<ToolCall>) {
    let mut registry = Registry::new();
    let mut batch = Vec::with_capacity(calls);
    for index in 0..tools {
        let name = ToolName::new(format!("tool-{index:04}")).expect("a tool name");
        registry.register(Arc::new(Answer { name: name.clone() }));
        if index < calls {
            batch.push(ToolCall {
                id: format!("call-{index}"),
                name,
                arguments: ToolArguments::new(r#"{"value":"x"}"#).expect("arguments"),
            });
        }
    }
    // A batch larger than the catalogue cycles, so the lookup is not always the first entry.
    for index in 0..calls.saturating_sub(tools) {
        let name = ToolName::new(format!("tool-{:04}", index % tools.max(1))).expect("a name");
        batch.push(ToolCall {
            id: format!("call-{index}"),
            name,
            arguments: ToolArguments::new(r#"{"value":"x"}"#).expect("arguments"),
        });
    }
    (registry, batch)
}

fn main() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let capabilities = CapSet::new();

    for tools in [1, 100] {
        for calls in [1, 10, 100] {
            let (registry, batch) = fixture(tools, calls);
            let view = capabilities.view();
            report(
                &format!("dispatch {calls} call(s) over {tools} tool(s)"),
                time_rows(200, || {
                    let results = runtime.block_on(registry.call_batch(black_box(&batch), &view));
                    black_box(results.len());
                }),
            );
        }
    }
}
