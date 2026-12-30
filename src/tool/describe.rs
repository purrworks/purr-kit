//! A tool whose description the caller writes.
//!
//! A description is what a model reads to decide whether to call a tool, and it is the one part of a
//! definition a caller can rewrite without disagreeing with the implementation. Left alone it is fixed
//! by whoever built the tool, so the crate's own tools would be a frozen commitment to a sentence, and a
//! server's — often long, sometimes vague — could not be trimmed for a prompt budget. [`Described`]
//! replaces that sentence and nothing else, so a tool a caller re-worded still answers exactly as it
//! answered before.

use std::sync::Arc;

use async_trait::async_trait;

use crate::error::Result;
use crate::message::{Content, ToolArguments, ToolDefinition};

use super::binding::Binding;
use super::capability::CapabilitySlot;
use super::registry::{Tool, ToolMeta};

/// A tool with a description of the caller's choosing.
///
/// [`new`](Described::new) takes the tool and the text; every other field of the definition, the
/// declared needs and the advisory metadata are the inner tool's own. The wrapper holds an `Arc` and a
/// `String`, so it is cheap to build and shares the tool it wraps rather than copying it.
///
/// # What it may not change
///
/// The name and the input schema are not overridable, deliberately. A schema is what an implementation
/// parses its arguments with, so a definition that disagreed with it would make the call protocol and
/// the implementation disagree at a place far from the cause; a name is the model's call target, the
/// registry's key and part of what a cached prompt holds, so an override there would rename a tool
/// without renaming it.
///
/// # What a caller should expect
///
/// Two things follow from a definition that changed by value, and both are the point rather than a
/// side effect. [`Refresh::changed`](super::Refresh) reports the tool the next time the registry
/// refreshes it — which is also what invalidates a cached prompt prefix — and [`Lexical`](super::Lexical)
/// reranks it, because a description is half of what that index reads. Tuning retrieval and fitting a
/// prompt budget are therefore one operation seen from two sides, and the same wrapper serves both.
///
/// # An empty description
///
/// Allowed: nothing here has a rule about how long a description must be, and a caller may want a
/// definition reduced to its name. What it costs is the tool's half of a search. `Lexical` indexes the
/// name and the description, so a tool described by nothing is found by its name and by no term that
/// says what it is for — a caller trimming a long server description down to none has spent the
/// retrieval to buy the prompt budget, which is a decision rather than a failure.
pub struct Described {
    inner: Arc<dyn Tool>,
    description: String,
}

impl Described {
    /// Wrap a tool, replacing the description a model reads.
    #[must_use]
    pub fn new(inner: Arc<dyn Tool>, description: impl Into<String>) -> Self {
        Self {
            inner,
            description: description.into(),
        }
    }
}

#[async_trait]
impl Tool for Described {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            description: self.description.clone(),
            ..self.inner.definition()
        }
    }

    fn needs(&self) -> &'static [CapabilitySlot] {
        self.inner.needs()
    }

    fn meta(&self) -> ToolMeta {
        self.inner.meta()
    }

    /// The inner tool's execution, with the binding this call was granted.
    ///
    /// Forwarded rather than rebuilt: the registry narrows a binding to what a tool declared, and a
    /// wrapper that assembled one of its own would be a second place authority is granted, far from
    /// the check that produced it.
    async fn execute(&self, binding: Binding<'_>, arguments: &ToolArguments) -> Result<Content> {
        self.inner.execute(binding, arguments).await
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    use super::*;
    use crate::message::{Part, ToolName};
    use crate::tool::{CapSet, Capability, Registry, ToolProgressSink};

    /// An inner tool that answers with a fixed text and records how it was called.
    ///
    /// Its definition is deliberately not the default one — a name, a description and a schema a test
    /// can compare against — so "only the description changed" is an assertion rather than a
    /// coincidence.
    struct Inner {
        needs: &'static [CapabilitySlot],
        meta: ToolMeta,
        progress: Option<Part>,
        calls: AtomicU32,
        bound: AtomicBool,
    }

    /// A capability for these tests: what a wrapper has to forward is a slot, not a name.
    trait Index: Send + Sync {}

    impl Capability for dyn Index {
        const NAME: &'static str = "test/index";
    }

    impl Inner {
        fn new() -> Self {
            Self {
                needs: &[],
                meta: ToolMeta::default(),
                progress: None,
                calls: AtomicU32::new(0),
                bound: AtomicBool::new(false),
            }
        }
    }

    #[async_trait]
    impl Tool for Inner {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: ToolName::new("readme").unwrap(),
                description: "Both directions".to_owned(),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                }),
            }
        }

        fn needs(&self) -> &'static [CapabilitySlot] {
            self.needs
        }

        fn meta(&self) -> ToolMeta {
            self.meta
        }

        async fn execute(
            &self,
            binding: Binding<'_>,
            _arguments: &ToolArguments,
        ) -> Result<Content> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.bound.store(binding.valid(), Ordering::SeqCst);
            if let Some(part) = &self.progress {
                binding.progress().emit(part.clone());
            }
            Ok(Content::text("inner"))
        }
    }

    fn wrapped(inner: &Arc<Inner>) -> Described {
        Described::new(
            Arc::clone(inner) as Arc<dyn Tool>,
            "Read a manifest at a path",
        )
    }

    #[test]
    fn a_wrapper_rewrites_the_description_and_no_other_definition_field() {
        let inner = Arc::new(Inner::new());
        let unwrapped = inner.definition();
        let definition = wrapped(&inner).definition();

        assert_eq!(definition.description, "Read a manifest at a path");
        assert_ne!(
            definition.description, unwrapped.description,
            "the inner tool's own description is the one replaced"
        );
        assert_eq!(
            definition.name, unwrapped.name,
            "a name is the model's call target and the registry's key, so it is not a caller's to rewrite"
        );
        assert_eq!(
            definition.input_schema, unwrapped.input_schema,
            "a schema is what the implementation parses arguments with, so a definition must not disagree with it"
        );
    }

    #[test]
    fn the_declared_needs_are_the_inner_tools() {
        let inner = Arc::new(Inner {
            needs: &[<dyn Index as Capability>::SLOT],
            ..Inner::new()
        });

        assert_eq!(
            wrapped(&inner).needs(),
            [<dyn Index as Capability>::SLOT],
            "a wrapper declares what the tool it wraps declares, or the registry narrows the wrong set"
        );
    }

    #[test]
    fn the_advisory_metadata_is_the_inner_tools() {
        let claiming = ToolMeta {
            rate_limit_per_minute: Some(30),
            mutates_state: true,
            self_timeout: true,
        };
        let inner = Arc::new(Inner {
            meta: claiming,
            ..Inner::new()
        });

        assert_eq!(
            wrapped(&inner).meta(),
            claiming,
            "a retry decision is made about the tool that runs, not about the text a model read"
        );
    }

    #[tokio::test]
    async fn execution_reaches_the_inner_tool() {
        let inner = Arc::new(Inner::new());
        let content = wrapped(&inner)
            .execute(Binding::empty(), &ToolArguments::empty())
            .await
            .unwrap();

        assert_eq!(content, Content::text("inner"));
        assert_eq!(
            inner.calls.load(Ordering::SeqCst),
            1,
            "the wrapper runs the inner tool rather than a copy of its definition"
        );
    }

    #[tokio::test]
    async fn the_binding_is_handed_over_rather_than_rebuilt() {
        // The two bindings a tool can tell apart are "nothing was assembled" and "one arrived carrying
        // an empty view", so the inner tool records which it was given. A wrapper that assembled its
        // own — `Binding::empty()` is the one an implementer reaches for — is caught here.
        let inner = Arc::new(Inner::new());
        let set = CapSet::new();

        wrapped(&inner)
            .execute(Binding::new(set.view()), &ToolArguments::empty())
            .await
            .unwrap();

        assert!(
            inner.bound.load(Ordering::SeqCst),
            "the inner tool was handed the binding this call granted"
        );
    }

    #[tokio::test]
    async fn progress_reported_by_the_inner_tool_reaches_the_calls_sink() {
        // A wrapper that rebuilt the binding would drop the sink along with anything else the call was
        // granted. The inner tool emits one part and the sink records it, so a lost binding is visible.
        struct Recording {
            parts: std::sync::Mutex<Vec<Part>>,
        }

        impl ToolProgressSink for Recording {
            fn report(&self, _tool: &ToolName, _call_id: Option<&str>, part: Part) {
                self.parts.lock().unwrap().push(part);
            }
        }

        let reported = Part::Text {
            text: "working".to_owned(),
            citations: Vec::new(),
            transcript: None,
        };
        let inner = Arc::new(Inner {
            progress: Some(reported.clone()),
            ..Inner::new()
        });
        let sink = Recording {
            parts: std::sync::Mutex::new(Vec::new()),
        };
        let set = CapSet::new();
        let name = inner.definition().name;
        let binding = Binding::with_progress(set.view(), &name, None, &sink);

        wrapped(&inner)
            .execute(binding, &ToolArguments::empty())
            .await
            .unwrap();

        assert_eq!(
            sink.parts.lock().unwrap().clone(),
            vec![reported],
            "the wrapper hands over the binding, so the inner tool's progress reaches the call's sink"
        );
    }

    #[tokio::test]
    async fn a_wrapped_tool_reports_progress_through_the_registry_sink() {
        struct Recording {
            seen: std::sync::Mutex<Vec<(ToolName, Option<String>, Part)>>,
        }

        impl ToolProgressSink for Recording {
            fn report(&self, tool: &ToolName, call_id: Option<&str>, part: Part) {
                self.seen
                    .lock()
                    .unwrap()
                    .push((tool.clone(), call_id.map(str::to_owned), part));
            }
        }

        let reported = Part::Text {
            text: "working".to_owned(),
            citations: Vec::new(),
            transcript: None,
        };
        let inner = Arc::new(Inner {
            progress: Some(reported.clone()),
            ..Inner::new()
        });
        let name = inner.definition().name;
        let mut registry = Registry::new();
        registry.register(Arc::new(wrapped(&inner)) as Arc<dyn Tool>);
        let set = CapSet::new();
        let sink = Recording {
            seen: std::sync::Mutex::new(Vec::new()),
        };

        let content = registry
            .call_with_progress(&name, &set.view(), &ToolArguments::empty(), &sink)
            .await
            .unwrap();

        assert_eq!(content, Content::text("inner"));
        assert_eq!(
            sink.seen.lock().unwrap().clone(),
            vec![(name, None, reported)],
            "the registry's sink receives the wrapped tool's progress under the dispatched name"
        );
    }
}
