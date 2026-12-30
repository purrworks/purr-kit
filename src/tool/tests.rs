#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use super::*;
use crate::message::{Content, MediaSource, Part, ToolArguments, ToolName};
use crate::search::Query;
use crate::{Error, ErrorKind};

/// A capability purr-kit does not ship, to prove that adding one does not change this crate.
trait Ledger: Send + Sync {
    fn entries(&self) -> u32;
}

impl Capability for dyn Ledger {
    const NAME: &'static str = "test/ledger";
}

/// A second capability declaring the name [`Ledger`] already declared, on purpose: the pair is what a
/// slot exists to tell apart.
trait Journal: Send + Sync {}

impl Capability for dyn Journal {
    const NAME: &'static str = "test/ledger";
}

struct Paper;

impl Journal for Paper {}

/// A capability nothing here provides, so a lookup has a name to miss.
trait Notes: Send + Sync {}

impl Capability for dyn Notes {
    const NAME: &'static str = "test/notes";
}

struct Notebook(u32);

impl Ledger for Notebook {
    fn entries(&self) -> u32 {
        self.0
    }
}

struct Memo;

impl Notes for Memo {}

/// A tool that tries to reach a capability it did not declare by re-narrowing its binding.
struct Wider;

#[async_trait]
impl Tool for Wider {
    fn definition(&self) -> crate::message::ToolDefinition {
        definition("wider")
    }

    fn needs(&self) -> &'static [CapabilitySlot] {
        &[<dyn Ledger as Capability>::SLOT]
    }

    async fn execute(
        &self,
        binding: Binding<'_>,
        _arguments: &ToolArguments,
    ) -> crate::error::Result<Content> {
        let direct = binding.get::<dyn Notes>().is_ok();
        let re_narrowed = binding.caps().narrowed(&Allow::of(&[
            <dyn Notes as Capability>::SLOT,
            <dyn Ledger as Capability>::SLOT,
        ]));
        let via_narrow = re_narrowed.get::<dyn Notes>().is_ok();
        let ledger = re_narrowed.get::<dyn Ledger>().is_ok();
        Ok(Content::text(format!("{direct}:{via_narrow}:{ledger}")))
    }
}

/// A tool whose `needs()` counts how many times the registry read it during a call.
struct Counted {
    reads: Arc<AtomicU32>,
}

#[async_trait]
impl Tool for Counted {
    fn definition(&self) -> crate::message::ToolDefinition {
        definition("counted")
    }

    fn needs(&self) -> &'static [CapabilitySlot] {
        self.reads.fetch_add(1, Ordering::SeqCst);
        &[<dyn Ledger as Capability>::SLOT]
    }

    async fn execute(
        &self,
        _binding: Binding<'_>,
        _arguments: &ToolArguments,
    ) -> crate::error::Result<Content> {
        Ok(Content::text("ok"))
    }
}

fn empty_args() -> ToolArguments {
    ToolArguments::empty()
}

fn tool_name(name: &str) -> ToolName {
    ToolName::new(name).unwrap()
}

fn definition(name: &str) -> crate::message::ToolDefinition {
    described(name, &format!("Run {name}"))
}

/// A definition whose description the test chooses, so two tools under one name differ by value.
fn described(name: &str, description: &str) -> crate::message::ToolDefinition {
    crate::message::ToolDefinition {
        name: tool_name(name),
        description: description.to_owned(),
        input_schema: serde_json::json!({"type": "object"}),
    }
}

struct Plain {
    calls: AtomicU32,
}

#[async_trait]
impl Tool for Plain {
    fn definition(&self) -> crate::message::ToolDefinition {
        definition("plain")
    }

    async fn execute(
        &self,
        _binding: Binding<'_>,
        _arguments: &ToolArguments,
    ) -> crate::error::Result<Content> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(Content::text("ok"))
    }
}

struct Needy {
    calls: AtomicU32,
}

#[async_trait]
impl Tool for Needy {
    fn definition(&self) -> crate::message::ToolDefinition {
        definition("needy")
    }

    fn needs(&self) -> &'static [CapabilitySlot] {
        &[<dyn Ledger as Capability>::SLOT]
    }

    async fn execute(
        &self,
        _binding: Binding<'_>,
        _arguments: &ToolArguments,
    ) -> crate::error::Result<Content> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(Content::text("ran"))
    }
}

/// A tool that answers under a name given at construction, for tests about ordering.
struct Arrived {
    name: &'static str,
    calls: AtomicU32,
}

#[async_trait]
impl Tool for Arrived {
    fn definition(&self) -> crate::message::ToolDefinition {
        definition(self.name)
    }

    async fn execute(
        &self,
        _binding: Binding<'_>,
        _arguments: &ToolArguments,
    ) -> crate::error::Result<Content> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(Content::text(self.name))
    }
}

/// A local tool whose definition changes every time it is read.
///
/// A refresh must not compare a process tool's definition: it is the same registered value before and
/// after, and reading it would report a change that no refresh caused.
struct Drifting {
    reads: Arc<AtomicU32>,
}

#[async_trait]
impl Tool for Drifting {
    fn definition(&self) -> crate::message::ToolDefinition {
        let read = self.reads.fetch_add(1, Ordering::SeqCst);
        described("drifting", &format!("Dynamic definition {read}"))
    }

    async fn execute(
        &self,
        _binding: Binding<'_>,
        _arguments: &ToolArguments,
    ) -> crate::error::Result<Content> {
        Ok(Content::text("ok"))
    }
}

/// A tool that reports the parts it was given while it runs, optionally failing afterwards.
///
/// `enabled` records what the binding told it about the call, so a test can tell an inert binding
/// from one attached to a sink.
struct Reporting {
    name: &'static str,
    needs: &'static [CapabilitySlot],
    parts: Vec<Part>,
    fails: bool,
    enabled: AtomicBool,
    calls: AtomicU32,
}

impl Reporting {
    fn new(name: &'static str, parts: Vec<Part>) -> Self {
        Self {
            name,
            needs: &[],
            parts,
            fails: false,
            enabled: AtomicBool::new(false),
            calls: AtomicU32::new(0),
        }
    }

    fn failing(name: &'static str, parts: Vec<Part>) -> Self {
        Self {
            fails: true,
            ..Self::new(name, parts)
        }
    }

    fn needing(mut self, needs: &'static [CapabilitySlot]) -> Self {
        self.needs = needs;
        self
    }
}

#[async_trait]
impl Tool for Reporting {
    fn definition(&self) -> crate::message::ToolDefinition {
        definition(self.name)
    }

    fn needs(&self) -> &'static [CapabilitySlot] {
        self.needs
    }

    async fn execute(
        &self,
        binding: Binding<'_>,
        _arguments: &ToolArguments,
    ) -> crate::error::Result<Content> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.enabled
            .store(binding.progress().enabled(), Ordering::SeqCst);
        for part in &self.parts {
            binding.progress().emit(part.clone());
        }
        if self.fails {
            return Err(Error::new(
                ErrorKind::Unavailable,
                format!("{} failed after progress", self.name),
            ));
        }
        Ok(Content::text(format!("{} finished", self.name)))
    }
}

/// One progress event a [`Recorder`] received, exactly as the sink saw it.
#[derive(Debug, Clone, PartialEq)]
struct Reported {
    tool: ToolName,
    call_id: Option<String>,
    part: Part,
}

/// A sink that keeps every reported event in order.
#[derive(Default)]
struct Recorder {
    reported: Mutex<Vec<Reported>>,
}

impl Recorder {
    fn reported(&self) -> Vec<Reported> {
        self.reported.lock().unwrap().clone()
    }
}

impl ToolProgressSink for Recorder {
    fn report(&self, tool: &ToolName, call_id: Option<&str>, part: Part) {
        self.reported.lock().unwrap().push(Reported {
            tool: tool.clone(),
            call_id: call_id.map(str::to_owned),
            part,
        });
    }
}

#[test]
fn a_tool_receives_only_what_it_declared() {
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(3)));

    let allow = Allow::of(&[]);
    let binding = Binding::new(set.view().narrowed(&allow));

    assert!(
        binding.get::<dyn Ledger>().is_err(),
        "a capability it did not declare is absent from its binding"
    );
    assert!(
        set.view().get::<dyn Ledger>().is_ok(),
        "the set does carry it, so the absence is the narrowing rather than the assembly"
    );
}

#[test]
fn one_value_is_found_by_its_name_and_no_other() {
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(3)));

    assert!(set.has(<dyn Ledger as Capability>::SLOT));
    assert!(
        !set.has(<dyn Notes as Capability>::SLOT),
        "a name nothing is provided under is not a slot this set carries"
    );
    assert_eq!(
        set.get::<dyn Ledger>().map(|ledger| ledger.entries()),
        Some(3)
    );
}

#[test]
fn a_slot_is_the_name_and_the_type_that_declared_it() {
    // The first assertion fails if equality ever becomes always-false; the second fails if the identity
    // is dropped back to the name, or if it is taken from the function pointer a slot carries — two
    // distinct types may be folded onto one address, and that would read as one capability.
    assert_eq!(
        CapabilitySlot::of::<dyn Ledger>(),
        CapabilitySlot::of::<dyn Ledger>(),
        "one type is one slot"
    );
    assert_ne!(
        CapabilitySlot::of::<dyn Ledger>(),
        CapabilitySlot::of::<dyn Journal>(),
        "two types declaring one name are two capabilities"
    );
    assert_eq!(
        <dyn Ledger as Capability>::SLOT,
        CapabilitySlot::of::<dyn Ledger>(),
        "the const a tool declares with is the slot its type is carried in"
    );
    assert_eq!(
        <dyn Ledger as Capability>::SLOT.name(),
        <dyn Ledger as Capability>::NAME,
        "a tool writes the type, so there is no string left to spell wrong"
    );
}

#[test]
fn a_name_carried_by_another_type_is_a_mismatch_and_not_an_absence() {
    // The failure this replaces: the name matched, `has` said yes, the narrowing passed, and the
    // downcast failed with a message that claimed the call did not carry a capability it did carry.
    let mut set = CapSet::new();
    set.provide::<dyn Journal>(Arc::new(Paper));

    let unmet = set.unsatisfied(&[<dyn Ledger as Capability>::SLOT]);
    assert_eq!(unmet.len(), 1, "the tool's declaration cannot be served");
    assert_eq!(
        unmet[0].carried,
        Some(<dyn Journal as Capability>::SLOT),
        "the report says the name is held, and by which type"
    );

    let error = set.view().get::<dyn Ledger>().err().unwrap();
    assert_eq!(error.kind, crate::ErrorKind::Unsupported);
    assert_eq!(
        error.field.as_deref(),
        Some(<dyn Ledger as Capability>::NAME),
        "the capability is the field to fix, as it is for an absence"
    );
    assert!(
        error.message.contains(<dyn Ledger as Capability>::NAME),
        "the message names the capability: {error:?}"
    );
    assert!(
        error.message.contains("Journal"),
        "and the type that carries the name: {error:?}"
    );
    assert!(
        error.message.contains("Ledger"),
        "and the type that was asked for, on the other side of it: {error:?}"
    );
    assert!(
        !error.message.contains("does not carry"),
        "it is not an absence, and saying so would send the reader looking for a provider they wrote: {error:?}"
    );
}

#[test]
fn a_second_provider_of_another_type_is_visible_where_the_first_one_went() {
    // Two types declaring one name cannot both fill the slot, so the later value is the one held — an
    // insert may not do otherwise — and what it may not be is silent. A tool that declared the replaced
    // type is refused, with the type that holds the name in the message.
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(7)));
    set.provide::<dyn Journal>(Arc::new(Paper));

    assert_eq!(set.view().len(), 1, "one value per name");
    assert!(
        set.get::<dyn Journal>().is_some(),
        "the last provider is the value the set holds"
    );
    assert!(
        set.get::<dyn Ledger>().is_none(),
        "and the replaced one is not answered for"
    );

    let unmet = set.unsatisfied(&[<dyn Ledger as Capability>::SLOT]);
    assert_eq!(
        unmet.len(),
        1,
        "so a tool that declared it cannot be served"
    );
    assert_eq!(unmet[0].carried, Some(<dyn Journal as Capability>::SLOT));
    assert!(
        unmet[0].to_string().contains("Journal") && unmet[0].to_string().contains("Ledger"),
        "the report names what is there and what was asked for: {unmet:?}"
    );
}

#[test]
fn providing_the_same_name_twice_replaces_it() {
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(7)));
    set.provide::<dyn Ledger>(Arc::new(Notebook(9)));

    assert_eq!(set.view().len(), 1, "one value per name");
    assert_eq!(
        set.view().get::<dyn Ledger>().unwrap().entries(),
        9,
        "the second value is the one left"
    );
}

#[tokio::test]
async fn a_missing_capability_is_a_gap_this_caller_can_see() {
    let mut registry = Registry::new();
    registry.register(Arc::new(Needy {
        calls: AtomicU32::new(0),
    }));

    let empty = CapSet::new();
    assert_eq!(registry.unsatisfied(&empty), vec![tool_name("needy")]);
}

#[tokio::test]
async fn a_call_for_a_tool_that_needs_more_is_refused_and_never_runs() {
    let needy = Arc::new(Needy {
        calls: AtomicU32::new(0),
    });
    let mut registry = Registry::new();
    let counted: Arc<Needy> = Arc::clone(&needy);
    registry.register(counted);

    let empty = CapSet::new();
    let error = registry
        .call(&tool_name("needy"), &empty.view(), &empty_args())
        .await
        .unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::Unsupported);
    assert!(
        error.message.contains(<dyn Ledger as Capability>::NAME),
        "{error:?}"
    );
    assert_eq!(
        needy.calls.load(Ordering::SeqCst),
        0,
        "a refused call never reaches the tool"
    );
}

#[tokio::test]
async fn a_tool_whose_name_is_carried_by_another_type_is_refused_at_assembly() {
    // The refusal where a deployment notices it: `unsatisfied` before the turn, and the call's own
    // message naming both types rather than reporting a capability nothing is missing.
    let needy = Arc::new(Needy {
        calls: AtomicU32::new(0),
    });
    let mut registry = Registry::new();
    let counted: Arc<Needy> = Arc::clone(&needy);
    registry.register(counted);

    let mut set = CapSet::new();
    set.provide::<dyn Journal>(Arc::new(Paper));

    assert_eq!(
        registry.unsatisfied(&set),
        vec![tool_name("needy")],
        "a wrong type is an assembly gap, not a call-time surprise"
    );

    let error = registry
        .call(&tool_name("needy"), &set.view(), &empty_args())
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind, crate::ErrorKind::Unsupported);
    assert!(
        error.message.contains("Journal") && error.message.contains("Ledger"),
        "the message names the type that is there and the one that was asked for: {error:?}"
    );
    assert_eq!(
        needy.calls.load(Ordering::SeqCst),
        0,
        "a refused call never reaches the tool"
    );
}

#[tokio::test]
async fn a_tool_that_declares_no_capability_needs_no_annotation_and_runs() {
    // The default `needs()` is empty, so a tool that reads nothing writes nothing — an empty set serves
    // it, which is what makes a tool testable with no scaffolding at all.
    let plain = Arc::new(Plain {
        calls: AtomicU32::new(0),
    });
    assert!(
        plain.needs().is_empty(),
        "a tool that declares nothing is not made to declare an empty list"
    );
    let calls: Arc<Plain> = Arc::clone(&plain);
    let mut registry = Registry::new();
    registry.register(calls);

    let set = CapSet::new();
    assert!(registry.unsatisfied(&set).is_empty(), "nothing is missing");
    let content = registry
        .call(&tool_name("plain"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(content.as_text(), "ok");
    assert_eq!(plain.calls.load(Ordering::SeqCst), 1, "and it ran");
}

#[tokio::test]
async fn a_call_by_typed_name_reaches_the_tool() {
    let mut registry = Registry::new();
    registry.register(Arc::new(Plain {
        calls: AtomicU32::new(0),
    }));

    let set = CapSet::new();
    let content = registry
        .call(&tool_name("plain"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(content.as_text(), "ok");
}

#[tokio::test]
async fn a_name_nobody_registered_is_refused_by_name() {
    let registry = Registry::new();
    let set = CapSet::new();
    let error = registry
        .call(&tool_name("ghost"), &set.view(), &empty_args())
        .await
        .unwrap_err();
    assert_eq!(error.kind, crate::ErrorKind::NotFound);
    assert!(error.message.contains("ghost"), "{error:?}");
    assert_eq!(error.field.as_deref(), Some("tool"));
}

#[test]
fn registering_the_same_name_twice_replaces_rather_than_shadows() {
    let mut registry = Registry::new();
    registry.register(Arc::new(Plain {
        calls: AtomicU32::new(0),
    }));
    registry.register(Arc::new(Plain {
        calls: AtomicU32::new(0),
    }));
    assert_eq!(registry.definitions().len(), 1);
}

#[tokio::test]
async fn a_tool_registered_after_a_refresh_is_the_one_a_call_runs() {
    // `register` changes the process's index, not the snapshot: a call must see the replacement even
    // though the snapshot that is serving was built before it. The definition is asserted too, because
    // a call that reached the new tool while `definitions` still described the old one would split the
    // two halves of the same catalogue.
    let mut registry = Registry::new();
    registry.register(says("shared", "the first"));
    registry.refresh().await;

    registry.register(says("shared", "the second"));
    registry.register(says("added", "added later"));

    let set = CapSet::new();
    let answer = registry
        .call(&tool_name("shared"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "the second");
    let answer = registry
        .call(&tool_name("added"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "added later");
    assert_eq!(tool_names(&registry), ["added", "shared"]);
    assert_eq!(registry.definitions()[1].description, "the second");

    // Replacing the one tool that was serving has to replace the index, not just append to it: a
    // vector-only replacement would leave a call answering from the removed tool.
    let mut single = Registry::new();
    single.register(says("only", "the first"));
    single.register(says("only", "the second"));
    let answer = single
        .call(&tool_name("only"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "the second");
    assert_eq!(single.definitions().len(), 1);
}

#[tokio::test]
async fn a_clones_local_tools_are_callable_independently_of_the_original() {
    // A clone copies the local index as well as the snapshot: a test that only called a source-served
    // tool would exercise the snapshot half and leave this one to rot. Registering on the clone then
    // leaves the original alone, which is the other half of being a value.
    let mut registry = Registry::new();
    registry.register(says("local", "from this process"));
    let mut clone = registry.clone();
    let set = CapSet::new();
    let answer = clone
        .call(&tool_name("local"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "from this process");

    clone.register(says("local", "registered on the clone"));
    let answer = clone
        .call(&tool_name("local"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "registered on the clone");
    let answer = registry
        .call(&tool_name("local"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "from this process");
}

#[tokio::test]
async fn a_local_tool_takes_a_name_back_when_the_source_stops_serving_it() {
    // The local index does not disappear when a source takes a name; it only loses precedence. When
    // the source drops the name, the registered tool is the one a call must reach again.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("shared", "from the source")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;
    registry.register(says("shared", "from this process"));

    source.serves([]);
    registry.refresh().await;
    let set = CapSet::new();
    let answer = registry
        .call(&tool_name("shared"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "from this process");
}

#[tokio::test]
async fn a_name_that_is_not_a_tool_name_is_absent_rather_than_matched() {
    // `ToolName` is a validated type, and `meta` is the one method that takes a `&str`: a string that
    // cannot be a name must not resolve by another spelling.
    let mut registry = Registry::new();
    registry.register(says("valid", "valid"));
    registry.refresh().await;
    assert!(registry.meta("valid").is_some());
    assert!(registry.meta("not a valid name").is_none());
    assert!(registry.meta("").is_none());
    let set = CapSet::new();
    assert!(
        registry
            .call(&tool_name("valid"), &set.view(), &empty_args())
            .await
            .is_ok(),
        "the valid name still resolves"
    );
}

#[test]
fn a_narrowed_view_hides_what_was_not_declared() {
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(3)));

    let allow = Allow::of(&[]);
    let narrowed = set.view().narrowed(&allow);
    assert!(!narrowed.has(<dyn Ledger as Capability>::SLOT));
    assert!(narrowed.get::<dyn Ledger>().is_err());
    assert!(narrowed.is_empty());
    assert_eq!(set.view().len(), 1, "the set itself still holds it");
}

#[test]
fn repeated_narrowing_can_only_shrink() {
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(1)));
    set.provide::<dyn Notes>(Arc::new(Memo));

    let both = Allow::of(&[
        <dyn Ledger as Capability>::SLOT,
        <dyn Notes as Capability>::SLOT,
    ]);
    let narrowed = set.view().narrowed(&both);
    assert_eq!(narrowed.len(), 2);

    let ledger_only = narrowed.narrowed(&Allow::of(&[<dyn Ledger as Capability>::SLOT]));
    assert_eq!(ledger_only.len(), 1);
    assert!(ledger_only.get::<dyn Ledger>().is_ok());
    assert!(ledger_only.get::<dyn Notes>().is_err());

    let widened_again = ledger_only.narrowed(&both);
    assert_eq!(
        widened_again.len(),
        1,
        "re-narrowing with a wider list must not widen the view"
    );
    assert!(widened_again.get::<dyn Notes>().is_err());

    let emptied = ledger_only.narrowed(&Allow::of(&[<dyn Notes as Capability>::SLOT]));
    assert!(emptied.is_empty());
}

#[tokio::test]
async fn a_tool_cannot_widen_the_binding_the_registry_narrowed() {
    let mut registry = Registry::new();
    registry.register(Arc::new(Wider));
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(2)));
    set.provide::<dyn Notes>(Arc::new(Memo));

    let content = registry
        .call(&tool_name("wider"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(
        content.as_text(),
        "false:false:true",
        "the undeclared capability stayed unreachable directly and through re-narrowing"
    );
}

#[tokio::test]
async fn a_tools_needs_are_read_once_per_call() {
    let reads = Arc::new(AtomicU32::new(0));
    let mut registry = Registry::new();
    registry.register(Arc::new(Counted {
        reads: Arc::clone(&reads),
    }));
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(1)));

    registry
        .call(&tool_name("counted"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(
        reads.load(Ordering::SeqCst),
        1,
        "the declared needs are read once for both the gap check and the narrowing"
    );
}

#[test]
fn an_application_adds_a_capability_purr_kit_does_not_ship() {
    // The point of a trait rather than an enum: purr-kit names no capability at all, and a tool reads this
    // one exactly as it would read any other.
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(7)));

    let allow = Allow::of(&[<dyn Ledger as Capability>::SLOT]);
    let binding = Binding::new(set.view().narrowed(&allow));

    let ledger = binding.get::<dyn Ledger>().unwrap();
    assert_eq!(ledger.entries(), 7);
    assert_eq!(binding.caps().len(), 1);
}

#[test]
fn a_binding_that_was_never_assembled_hands_out_nothing() {
    let binding = Binding::empty();
    assert!(!binding.valid());
    assert!(binding.get::<dyn Ledger>().is_err());
    assert!(binding.caps().is_empty());
}

#[test]
fn every_unsatisfied_capability_is_reported_once_in_a_stable_order() {
    let set = CapSet::new();
    assert_eq!(set.unsatisfied(&[]), Vec::<Unsatisfied>::new());
    let names = |gaps: &[Unsatisfied]| -> Vec<&'static str> {
        gaps.iter().map(|gap| gap.slot.name()).collect()
    };
    assert_eq!(
        names(&set.unsatisfied(&[
            <dyn Notes as Capability>::SLOT,
            <dyn Journal as Capability>::SLOT,
            <dyn Ledger as Capability>::SLOT,
            <dyn Notes as Capability>::SLOT,
        ])),
        vec!["test/ledger", "test/notes"],
        "sorted and deduplicated, so a report does not depend on declaration order"
    );
    assert!(
        set.unsatisfied(&[<dyn Ledger as Capability>::SLOT])
            .iter()
            .all(|gap| gap.carried.is_none()),
        "an empty set holds nothing, so every gap is an absence"
    );
}

#[test]
fn definitions_come_out_in_name_order_whatever_the_registration_order() {
    let mut registry = Registry::new();
    registry.register(Arc::new(Arrived {
        name: "zeta",
        calls: AtomicU32::new(0),
    }));
    registry.register(Arc::new(Arrived {
        name: "alpha",
        calls: AtomicU32::new(0),
    }));

    let names: Vec<String> = registry
        .definitions()
        .iter()
        .map(|definition| definition.name.as_str().to_owned())
        .collect();
    assert_eq!(names, vec!["alpha".to_owned(), "zeta".to_owned()]);
}

#[tokio::test]
async fn definitions_are_the_served_tools_in_name_order_across_contributors() {
    // Both indexes feed one catalogue, and a name collision keeps the winner rather than both. The
    // order is name order, not contributor order, because a prompt built from it must not depend on
    // which source was added first.
    let first = Arc::new(Controlled::new("first"));
    first.serves([
        says("zeta", "from the first source"),
        says("shared", "from the first source"),
    ]);
    let second = Arc::new(Controlled::new("second"));
    second.serves([
        says("alpha", "from the second source"),
        says("shared", "from the second source"),
    ]);

    let mut registry = Registry::new();
    registry.register(says("middle", "from this process"));
    registry.register(says("zeta", "from this process"));
    registry.add_source(Arc::clone(&first) as Arc<dyn Source>);
    registry.add_source(Arc::clone(&second) as Arc<dyn Source>);
    registry.refresh().await;

    let definitions = registry.definitions();
    let names: Vec<&str> = definitions
        .iter()
        .map(|definition| definition.name.as_str())
        .collect();
    assert_eq!(names, ["alpha", "middle", "shared", "zeta"]);
    let descriptions: Vec<&str> = definitions
        .iter()
        .map(|definition| definition.description.as_str())
        .collect();
    assert_eq!(
        descriptions,
        [
            "from the second source",
            "from this process",
            "from the second source",
            "from the first source",
        ],
        "a source beats a registered tool, and a later source beats an earlier one"
    );
}

#[test]
fn a_tools_own_claims_are_readable_through_the_registry() {
    struct Claiming;

    #[async_trait]
    impl Tool for Claiming {
        fn definition(&self) -> crate::message::ToolDefinition {
            definition("claiming")
        }

        fn meta(&self) -> ToolMeta {
            ToolMeta {
                rate_limit_per_minute: Some(30),
                mutates_state: true,
                self_timeout: true,
            }
        }

        async fn execute(
            &self,
            _binding: Binding<'_>,
            _arguments: &ToolArguments,
        ) -> crate::error::Result<Content> {
            Ok(Content::text("ok"))
        }
    }

    let mut registry = Registry::new();
    registry.register(Arc::new(Claiming));

    let meta = registry.meta("claiming").unwrap();
    assert_eq!(meta.rate_limit_per_minute, Some(30));
    assert!(
        meta.mutates_state,
        "a caller may retry only what says it is safe"
    );
    assert!(meta.self_timeout);
    assert!(registry.meta("nobody").is_none());
}

#[test]
fn extending_registers_every_tool_and_still_replaces_by_name() {
    let mut registry = Registry::new();
    registry.extend([
        Arc::new(Arrived {
            name: "one",
            calls: AtomicU32::new(0),
        }) as Arc<dyn Tool>,
        Arc::new(Arrived {
            name: "two",
            calls: AtomicU32::new(0),
        }),
    ]);
    assert_eq!(registry.definitions().len(), 2);

    registry.extend([Arc::new(Arrived {
        name: "one",
        calls: AtomicU32::new(0),
    }) as Arc<dyn Tool>]);
    assert_eq!(
        registry.definitions().len(),
        2,
        "a name that arrives twice is one tool"
    );
}

fn call(id: &str, name: &str) -> crate::message::ToolCall {
    crate::message::ToolCall {
        id: id.to_owned(),
        name: tool_name(name),
        arguments: ToolArguments::empty(),
    }
}

#[tokio::test]
async fn a_batch_answers_every_call_in_the_order_it_received_them() {
    // The failure this guards: a batch that returned errors would hide the calls that worked, and a
    // batch that reordered would not line up with the model's tool messages.
    let mut registry = Registry::new();
    registry.extend([Arc::new(Plain {
        calls: AtomicU32::new(0),
    }) as Arc<dyn Tool>]);

    let set = CapSet::new();
    let batch = [
        call("c1", "plain"),
        call("c2", "ghost"),
        call("c3", "plain"),
    ];
    let results = registry.call_batch(&batch, &set.view()).await;

    assert_eq!(results.len(), 3);
    assert_eq!(results[0].call_id, "c1");
    assert!(!results[0].is_error);
    assert_eq!(results[1].call_id, "c2");
    assert!(results[1].is_error, "an unknown name is answerable content");
    assert!(
        results[1].content.as_text().contains("ghost"),
        "the model reads which name failed: {:?}",
        results[1].content
    );
    assert_eq!(results[2].call_id, "c3");
    assert!(!results[2].is_error);
}

#[tokio::test]
async fn a_batch_turns_a_missing_capability_into_a_result_rather_than_a_refusal() {
    let mut registry = Registry::new();
    registry.register(Arc::new(Needy {
        calls: AtomicU32::new(0),
    }));

    let set = CapSet::new();
    let results = registry
        .call_batch(&[call("c1", "needy")], &set.view())
        .await;

    assert_eq!(results.len(), 1);
    assert!(results[0].is_error);
    assert!(
        results[0]
            .content
            .as_text()
            .contains(<dyn Ledger as Capability>::NAME),
        "{:?}",
        results[0].content
    );
}

#[tokio::test]
async fn a_batch_resolves_every_call_from_the_snapshot_it_started_with() {
    let first = Arc::new(GatedTool::new("first"));
    let source = Arc::new(Controlled::new("remote"));
    source.serves([
        Arc::clone(&first) as Arc<dyn Tool>,
        says("second", "before the refresh"),
    ]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;

    let set = CapSet::new();
    let view = set.view();
    let batch = [call("c1", "first"), call("c2", "second")];
    let mut running = std::pin::pin!(registry.call_batch(&batch, &view));
    assert!(poll_once(running.as_mut()).is_pending());
    assert!(
        first.entered.load(Ordering::SeqCst),
        "the batch is inside the first tool's call"
    );

    source.serves([says("second", "after the refresh")]);
    registry.refresh().await;
    first.open.store(true, Ordering::SeqCst);
    let results = running.await;

    assert_eq!(results.len(), 2);
    assert!(!results[0].is_error);
    assert_eq!(results[0].content, Content::text("first finished"));
    assert!(!results[1].is_error);
    assert_eq!(
        results[1].content,
        Content::text("before the refresh"),
        "the second call resolved from the snapshot the batch started with"
    );

    let after = registry
        .call(&tool_name("second"), &view, &empty_args())
        .await
        .unwrap();
    assert_eq!(
        after.as_text(),
        "after the refresh",
        "the refresh landed and governs the next call"
    );
}

#[tokio::test]
async fn a_batch_of_nothing_is_answered_with_nothing() {
    let registry = Registry::new();
    let set = CapSet::new();
    assert!(registry.call_batch(&[], &set.view()).await.is_empty());
}

#[test]
fn progress_without_a_sink_is_disabled_and_emitting_does_nothing() {
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(1)));

    let assembled = Binding::new(set.view());
    assert!(!assembled.progress().enabled());
    assembled.progress().emit(Part::Text {
        text: "ignored".to_owned(),
        citations: Vec::new(),
        transcript: None,
    });

    let empty = Binding::empty();
    assert!(!empty.progress().enabled());
    empty.progress().emit(Part::Text {
        text: "ignored".to_owned(),
        citations: Vec::new(),
        transcript: None,
    });
}

#[tokio::test]
async fn calls_without_a_sink_ignore_reported_progress_and_keep_their_result() {
    let reporter = Arc::new(Reporting::new(
        "reporting",
        vec![Part::Text {
            text: "working".to_owned(),
            citations: Vec::new(),
            transcript: None,
        }],
    ));
    let mut registry = Registry::new();
    registry.register(Arc::clone(&reporter) as Arc<dyn Tool>);
    let set = CapSet::new();

    let content = registry
        .call(&tool_name("reporting"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(content, Content::text("reporting finished"));
    assert!(
        !reporter.enabled.load(Ordering::SeqCst),
        "a call without a sink attaches no progress"
    );

    let results = registry
        .call_batch(&[call("c1", "reporting")], &set.view())
        .await;
    assert_eq!(results.len(), 1);
    assert!(!results[0].is_error);
    assert_eq!(results[0].content, Content::text("reporting finished"));
    assert!(
        !reporter.enabled.load(Ordering::SeqCst),
        "a batch without a sink attaches no progress either"
    );
    assert_eq!(reporter.calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_tool_reports_each_part_in_order_and_only_what_it_emits() {
    let parts = vec![
        Part::Text {
            text: "reading".to_owned(),
            citations: Vec::new(),
            transcript: None,
        },
        Part::Data {
            media_type: Some("application/json".to_owned()),
            value: serde_json::json!({"progress": 1}),
        },
        Part::Image {
            source: MediaSource::Inline {
                media_type: "image/png".to_owned(),
                bytes: vec![1, 2, 3],
            },
        },
    ];
    let reporter = Arc::new(Reporting::new("reporting", parts.clone()));
    let mut registry = Registry::new();
    registry.register(Arc::clone(&reporter) as Arc<dyn Tool>);
    let recorder = Recorder::default();
    let set = CapSet::new();
    let name = tool_name("reporting");

    let content = registry
        .call_with_progress(&name, &set.view(), &empty_args(), &recorder)
        .await
        .unwrap();

    assert_eq!(
        content,
        Content::text("reporting finished"),
        "progress parts are not merged into the returned content"
    );
    assert!(
        reporter.enabled.load(Ordering::SeqCst),
        "a call made with a sink has progress enabled"
    );
    let reported = recorder.reported();
    assert_eq!(
        reported.len(),
        parts.len(),
        "no extra progress is sent when the tool succeeds"
    );
    assert!(
        reported
            .iter()
            .all(|event| event.tool == name && event.call_id.is_none()),
        "each part carries the tool name and no call id: {reported:?}"
    );
    let received: Vec<Part> = reported.into_iter().map(|event| event.part).collect();
    assert_eq!(
        received, parts,
        "the sink receives every part unchanged and in order"
    );
}

#[tokio::test]
async fn a_batch_reports_each_call_progress_with_its_own_id_in_order() {
    let mut registry = Registry::new();
    registry.extend([
        Arc::new(Reporting::new(
            "first",
            vec![
                Part::Text {
                    text: "first-1".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
                Part::Text {
                    text: "first-2".to_owned(),
                    citations: Vec::new(),
                    transcript: None,
                },
            ],
        )) as Arc<dyn Tool>,
        Arc::new(Reporting::new(
            "second",
            vec![Part::Text {
                text: "second-1".to_owned(),
                citations: Vec::new(),
                transcript: None,
            }],
        )) as Arc<dyn Tool>,
    ]);
    let recorder = Recorder::default();
    let set = CapSet::new();
    let batch = [call("c1", "first"), call("c2", "second")];

    let results = registry
        .call_batch_with_progress(&batch, &set.view(), &recorder)
        .await;

    assert_eq!(results.len(), 2);
    assert_eq!(results[0].call_id, "c1");
    assert_eq!(results[0].content, Content::text("first finished"));
    assert!(!results[0].is_error);
    assert_eq!(results[1].call_id, "c2");
    assert_eq!(results[1].content, Content::text("second finished"));
    assert!(!results[1].is_error);

    let seen: Vec<(String, Option<String>, String)> = recorder
        .reported()
        .into_iter()
        .map(|event| {
            let text = match event.part {
                Part::Text { text, .. } => text,
                other => panic!("unexpected progress part: {other:?}"),
            };
            (event.tool.as_str().to_owned(), event.call_id, text)
        })
        .collect();
    assert_eq!(
        seen,
        [
            (
                "first".to_owned(),
                Some("c1".to_owned()),
                "first-1".to_owned(),
            ),
            (
                "first".to_owned(),
                Some("c1".to_owned()),
                "first-2".to_owned(),
            ),
            (
                "second".to_owned(),
                Some("c2".to_owned()),
                "second-1".to_owned(),
            ),
        ],
        "progress follows sequential execution and names each call"
    );
}

#[tokio::test]
async fn progress_reported_before_a_single_call_fails_is_kept() {
    let parts = vec![
        Part::Text {
            text: "starting".to_owned(),
            citations: Vec::new(),
            transcript: None,
        },
        Part::Data {
            media_type: None,
            value: serde_json::json!({"attempt": 1}),
        },
    ];
    let reporter = Arc::new(Reporting::failing("reporting", parts.clone()));
    let mut registry = Registry::new();
    registry.register(Arc::clone(&reporter) as Arc<dyn Tool>);
    let recorder = Recorder::default();
    let set = CapSet::new();

    let error = registry
        .call_with_progress(
            &tool_name("reporting"),
            &set.view(),
            &empty_args(),
            &recorder,
        )
        .await
        .unwrap_err();

    assert_eq!(error.kind, ErrorKind::Unavailable);
    assert!(error.message.contains("failed after progress"), "{error:?}");
    let received: Vec<Part> = recorder
        .reported()
        .into_iter()
        .map(|event| event.part)
        .collect();
    assert_eq!(
        received, parts,
        "progress emitted before the failure still arrives"
    );
}

#[tokio::test]
async fn a_batch_keeps_progress_from_a_call_that_then_fails() {
    let parts = vec![Part::Text {
        text: "almost".to_owned(),
        citations: Vec::new(),
        transcript: None,
    }];
    let mut registry = Registry::new();
    registry.register(Arc::new(Reporting::failing("reporting", parts.clone())) as Arc<dyn Tool>);
    let recorder = Recorder::default();
    let set = CapSet::new();

    let results = registry
        .call_batch_with_progress(&[call("c1", "reporting")], &set.view(), &recorder)
        .await;

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].call_id, "c1");
    assert!(
        results[0].is_error,
        "a failed tool is still a readable result"
    );
    assert!(
        results[0]
            .content
            .as_text()
            .contains("failed after progress"),
        "{:?}",
        results[0].content
    );
    let reported = recorder.reported();
    assert_eq!(reported.len(), 1);
    assert_eq!(reported[0].tool, tool_name("reporting"));
    assert_eq!(reported[0].call_id.as_deref(), Some("c1"));
    assert_eq!(reported[0].part, parts[0]);
}

#[tokio::test]
async fn an_unknown_tool_or_an_unsatisfied_capability_reports_no_progress() {
    let reporter = Arc::new(
        Reporting::new(
            "reporting",
            vec![Part::Text {
                text: "should not arrive".to_owned(),
                citations: Vec::new(),
                transcript: None,
            }],
        )
        .needing(&[<dyn Ledger as Capability>::SLOT]),
    );
    let mut registry = Registry::new();
    registry.register(Arc::clone(&reporter) as Arc<dyn Tool>);
    let recorder = Recorder::default();
    let set = CapSet::new();

    let error = registry
        .call_with_progress(&tool_name("ghost"), &set.view(), &empty_args(), &recorder)
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::NotFound);
    assert!(
        recorder.reported().is_empty(),
        "an unknown tool never runs, so it reports nothing"
    );

    let error = registry
        .call_with_progress(
            &tool_name("reporting"),
            &set.view(),
            &empty_args(),
            &recorder,
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(
        reporter.calls.load(Ordering::SeqCst),
        0,
        "an unsatisfied capability is refused before the tool runs"
    );
    assert!(
        recorder.reported().is_empty(),
        "a refused call reports no progress"
    );

    let results = registry
        .call_batch_with_progress(
            &[call("c1", "ghost"), call("c2", "reporting")],
            &set.view(),
            &recorder,
        )
        .await;
    assert_eq!(results.len(), 2);
    assert!(results.iter().all(|result| result.is_error));
    assert_eq!(reporter.calls.load(Ordering::SeqCst), 0);
    assert!(
        recorder.reported().is_empty(),
        "a batch reports nothing for calls that never ran"
    );
}

/// A tool that answers under a name the test chooses, and says which implementation answered.
///
/// Two sources can offer one name, so a test about which one is served needs tools that differ in more
/// than their type.
struct Says {
    name: &'static str,
    says: &'static str,
}

fn says(name: &'static str, answered: &'static str) -> Arc<dyn Tool> {
    Arc::new(Says {
        name,
        says: answered,
    })
}

#[async_trait]
impl Tool for Says {
    fn definition(&self) -> crate::message::ToolDefinition {
        described(self.name, self.says)
    }

    async fn execute(
        &self,
        _binding: Binding<'_>,
        _arguments: &ToolArguments,
    ) -> crate::error::Result<Content> {
        Ok(Content::text(self.says))
    }
}

/// A source the test drives: it lists what it was last given, or refuses.
struct Controlled {
    name: &'static str,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    listed: Vec<Arc<dyn Tool>>,
    failure: Option<Error>,
}

impl Controlled {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            state: Mutex::new(State::default()),
        }
    }

    /// Offer exactly these from the next listing on.
    fn serves(&self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) {
        let mut state = self.state.lock().unwrap();
        state.listed = tools.into_iter().collect();
        state.failure = None;
    }

    /// Refuse the next listing, the way a transport that cannot reach its server does.
    fn fails(&self, error: Error) {
        self.state.lock().unwrap().failure = Some(error);
    }
}

#[async_trait]
impl Source for Controlled {
    fn name(&self) -> &str {
        self.name
    }

    async fn list(&self) -> crate::error::Result<Vec<Arc<dyn Tool>>> {
        let state = self.state.lock().unwrap();
        match &state.failure {
            Some(error) => Err(error.clone()),
            None => Ok(state.listed.clone()),
        }
    }
}

/// A tool that parks inside `execute` until the test opens it.
struct GatedTool {
    name: &'static str,
    entered: AtomicBool,
    open: AtomicBool,
}

impl GatedTool {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            entered: AtomicBool::new(false),
            open: AtomicBool::new(false),
        }
    }
}

#[async_trait]
impl Tool for GatedTool {
    fn definition(&self) -> crate::message::ToolDefinition {
        definition(self.name)
    }

    async fn execute(
        &self,
        _binding: Binding<'_>,
        _arguments: &ToolArguments,
    ) -> crate::error::Result<Content> {
        self.entered.store(true, Ordering::SeqCst);
        std::future::poll_fn(|_| {
            if self.open.load(Ordering::SeqCst) {
                std::task::Poll::Ready(())
            } else {
                std::task::Poll::Pending
            }
        })
        .await;
        Ok(Content::text(format!("{} finished", self.name)))
    }
}

/// A source that parks inside `list` until the test opens it.
struct Gated {
    entered: AtomicBool,
    open: AtomicBool,
}

#[async_trait]
impl Source for Gated {
    fn name(&self) -> &str {
        "gated"
    }

    async fn list(&self) -> crate::error::Result<Vec<Arc<dyn Tool>>> {
        self.entered.store(true, Ordering::SeqCst);
        // A `Pending` the test opens by hand rather than a wakeup it waits for: the future is driven
        // below with a no-op waker, so nothing here registers one.
        std::future::poll_fn(|_| {
            if self.open.load(Ordering::SeqCst) {
                std::task::Poll::Ready(())
            } else {
                std::task::Poll::Pending
            }
        })
        .await;
        Ok(vec![says("remote", "from the source")])
    }
}

/// Poll a future once, with a waker that never wakes.
///
/// The gate above is opened by the test, so one poll is what asks "where did this stop"; nothing waits
/// for a wakeup, because the test is the only clock in it.
fn poll_once<F: std::future::Future>(future: std::pin::Pin<&mut F>) -> std::task::Poll<F::Output> {
    let waker = std::task::Waker::noop();
    let mut context = std::task::Context::from_waker(waker);
    future.poll(&mut context)
}

#[test]
fn an_unreachable_capability_on_a_narrowed_view_reads_as_not_available() {
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(3)));

    // The set carries it, so the un-narrowed assembly report has no gap.
    assert!(
        set.unsatisfied(&[<dyn Ledger as Capability>::SLOT])
            .is_empty()
    );

    // A view narrowed past it cannot hand it out; the gap says it is not available to this call,
    // and the message does not claim the set holds nothing under the name.
    let narrowed = set.view().narrowed(&Allow::of(&[]));
    let unmet = narrowed.unsatisfied(&[<dyn Ledger as Capability>::SLOT]);
    assert_eq!(unmet.len(), 1);
    assert_eq!(unmet[0].carried, None);
    assert_eq!(
        unmet[0].to_string(),
        "test/ledger (not available to this call)"
    );
}

#[test]
fn a_narrowed_view_still_reports_a_wrong_type_as_a_mismatch() {
    let mut set = CapSet::new();
    set.provide::<dyn Journal>(Arc::new(Paper));
    let narrowed = set
        .view()
        .narrowed(&Allow::of(&[<dyn Ledger as Capability>::SLOT]));
    let unmet = narrowed.unsatisfied(&[<dyn Ledger as Capability>::SLOT]);
    assert_eq!(unmet.len(), 1);
    assert_eq!(unmet[0].carried, Some(<dyn Journal as Capability>::SLOT));
}

#[tokio::test]
async fn a_local_registration_between_refreshes_is_served_immediately_and_not_reported() {
    let mut registry = Registry::new();
    assert!(registry.refresh().await.is_empty());

    registry.register(says("late", "registered after a refresh"));
    assert_eq!(
        tool_names(&registry),
        ["late"],
        "register publishes immediately"
    );

    let refresh = registry.refresh().await;
    assert!(
        refresh.is_empty(),
        "a refresh reports source listings, not a local registration: {refresh:?}"
    );
    assert_eq!(tool_names(&registry), ["late"]);
}

#[tokio::test]
async fn a_dynamic_local_definition_is_not_read_or_reported_as_changed_by_refresh() {
    let reads = Arc::new(AtomicU32::new(0));
    let mut registry = Registry::new();
    registry.register(Arc::new(Drifting {
        reads: Arc::clone(&reads),
    }));
    assert_eq!(
        reads.load(Ordering::SeqCst),
        1,
        "registration reads the definition once for its name"
    );

    let refresh = registry.refresh().await;
    assert!(refresh.is_empty(), "{refresh:?}");
    assert_eq!(
        reads.load(Ordering::SeqCst),
        1,
        "a refresh compares source tools, not local definitions"
    );

    assert!(registry.refresh().await.is_empty());
    assert_eq!(reads.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_source_definition_change_is_still_reported_as_changed() {
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("alpha", "first")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;

    source.serves([says("alpha", "second")]);
    let refresh = registry.refresh().await;

    assert_eq!(changed(&refresh), ["alpha"]);
    assert!(
        added(&refresh).is_empty() && removed(&refresh).is_empty(),
        "{refresh:?}"
    );
}

#[tokio::test]
async fn refresh_failures_are_sorted_by_source_name_not_question_order() {
    let zeta = Arc::new(Controlled::new("zeta"));
    zeta.fails(Error::new(ErrorKind::Unavailable, "down"));
    let alpha = Arc::new(Controlled::new("alpha"));
    alpha.fails(Error::new(ErrorKind::Unavailable, "down"));
    let mut registry = Registry::new();
    registry.add_source(zeta as Arc<dyn Source>);
    registry.add_source(alpha as Arc<dyn Source>);

    let refresh = registry.refresh().await;
    let names: Vec<&str> = refresh
        .failed
        .iter()
        .map(|failure| failure.source.as_str())
        .collect();
    assert_eq!(names, ["alpha", "zeta"]);
}

#[test]
fn default_metadata_assumes_a_tool_may_mutate_state() {
    let mut registry = Registry::new();
    registry.register(says("plain", "nothing claimed"));
    let meta = registry.meta("plain").unwrap();
    assert_eq!(meta, ToolMeta::default());
    assert!(
        meta.mutates_state,
        "a tool that claimed nothing must not be retried as though it were safe"
    );
    assert!(
        !meta.self_timeout,
        "a tool that bounds no time of its own needs a supervisor's deadline"
    );
    assert_eq!(meta.rate_limit_per_minute, None);
}

fn tool_names(registry: &Registry) -> Vec<String> {
    registry
        .definitions()
        .iter()
        .map(|definition| definition.name.as_str().to_owned())
        .collect()
}

fn added(refresh: &Refresh) -> Vec<&str> {
    refresh.added.iter().map(ToolName::as_str).collect()
}

fn changed(refresh: &Refresh) -> Vec<&str> {
    refresh.changed.iter().map(ToolName::as_str).collect()
}

fn removed(refresh: &Refresh) -> Vec<&str> {
    refresh.removed.iter().map(ToolName::as_str).collect()
}

#[tokio::test]
async fn a_source_that_fails_keeps_the_tools_it_served_and_says_why() {
    // A blip must not erase tools mid-conversation: a call that was legal one turn ago would answer
    // "no tool named" for a reason the model can neither see nor act on.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("search", "from the source")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    assert!(registry.refresh().await.failed.is_empty());

    source.fails(Error::new(ErrorKind::Unavailable, "the transport is down"));
    let refresh = registry.refresh().await;

    assert_eq!(
        tool_names(&registry),
        ["search"],
        "the tool it served is still served"
    );
    let set = CapSet::new();
    let answer = registry
        .call(&tool_name("search"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(
        answer.as_text(),
        "from the source",
        "the kept tool is still reachable by name"
    );
    assert_eq!(refresh.failed.len(), 1);
    assert_eq!(refresh.failed[0].source, "remote");
    assert_eq!(refresh.failed[0].error.kind, ErrorKind::Unavailable);
    assert!(
        refresh.is_empty(),
        "nothing the model sees changed, so a prompt may be kept"
    );

    let status = registry.status();
    assert_eq!(status.len(), 1);
    let Listing::Failed(error) = &status[0].listing else {
        panic!("the failure is reported later too: {:?}", status[0].listing);
    };
    assert_eq!(error.kind, ErrorKind::Unavailable);
    assert_eq!(
        status[0].tools, 1,
        "a source that failed still serves what it kept"
    );
}

#[tokio::test]
async fn a_first_failure_contributes_nothing_and_is_reported() {
    let source = Arc::new(Controlled::new("remote"));
    source.fails(Error::new(ErrorKind::Unavailable, "the transport is down"));
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);

    let refresh = registry.refresh().await;

    assert!(
        registry.definitions().is_empty(),
        "a source that never listed serves nothing"
    );
    assert_eq!(refresh.failed.len(), 1);
    assert_eq!(refresh.failed[0].source, "remote");
    assert!(
        refresh.failed[0].error.message.contains("transport"),
        "{:?}",
        refresh.failed[0]
    );
    assert_eq!(registry.status()[0].tools, 0);
    assert!(matches!(registry.status()[0].listing, Listing::Failed(_)));
}

#[tokio::test]
async fn a_source_that_was_never_listed_is_not_a_source_that_listed_nothing() {
    // Absence is not zero. A source nobody has asked and a source that answered with an empty list are
    // different facts, and a caller debugging a missing tool needs to tell them apart.
    let source = Arc::new(Controlled::new("remote"));
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);

    let status = registry.status();
    assert_eq!(status.len(), 1);
    assert_eq!(status[0].source, "remote");
    assert_eq!(status[0].listing, Listing::Never);
    assert_eq!(status[0].tools, 0);

    registry.refresh().await;
    assert_eq!(registry.status()[0].listing, Listing::Succeeded);
}

#[tokio::test]
async fn a_later_source_takes_a_colliding_name_and_the_report_says_so() {
    let first = Arc::new(Controlled::new("first"));
    first.serves([says("shared", "from the first source")]);
    let second = Arc::new(Controlled::new("second"));
    second.serves([says("shared", "from the second source")]);

    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&first) as Arc<dyn Source>);
    let arrived = registry.refresh().await;
    assert_eq!(added(&arrived), ["shared"]);

    registry.add_source(Arc::clone(&second) as Arc<dyn Source>);
    let refresh = registry.refresh().await;

    assert_eq!(
        added(&refresh),
        ["shared"],
        "the later source now answers to the name"
    );
    assert_eq!(
        removed(&refresh),
        ["shared"],
        "and the earlier one no longer serves it"
    );
    assert_eq!(
        tool_names(&registry),
        ["shared"],
        "one name is one tool, whichever source lost it"
    );

    // Which source answers is the order they were added in, not which one was quicker.
    let set = CapSet::new();
    let answer = registry
        .call(&tool_name("shared"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "from the second source");
}

#[tokio::test]
async fn a_source_takes_a_name_the_process_already_holds() {
    // `register` is the first contributor, so a source added afterwards replaces its tool — the same
    // rule one contributor further along, stated rather than left to whichever was read first.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("shared", "from the source")]);
    let mut registry = Registry::new();
    registry.register(says("shared", "from this process"));
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);

    let refresh = registry.refresh().await;

    assert_eq!(removed(&refresh), ["shared"]);
    assert_eq!(added(&refresh), ["shared"]);
    assert_eq!(
        registry.definitions()[0].description,
        "from the source",
        "the source's tool is the one served"
    );
}

#[tokio::test]
async fn a_listing_that_declares_a_capability_is_refused_rather_than_narrowed() {
    // A capability is a handle into this process, and a source's tools answer from somewhere else. A
    // registry that handed one over anyway would be a boundary that runs without holding — the silent
    // downgrade this crate does not do — so the whole listing is refused and the previous one keeps
    // serving.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("search", "from the source")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;

    source.serves([
        says("search", "from the source"),
        Arc::new(Needy {
            calls: AtomicU32::new(0),
        }) as Arc<dyn Tool>,
    ]);
    let refresh = registry.refresh().await;

    assert_eq!(
        tool_names(&registry),
        ["search"],
        "the tool that needs nothing is not served either: a listing is believed whole or not at all"
    );
    assert_eq!(refresh.failed.len(), 1);
    let error = &refresh.failed[0].error;
    assert_eq!(error.kind, ErrorKind::Unsupported);
    assert_eq!(error.field.as_deref(), Some("tool"));
    assert!(
        error.message.contains(<dyn Ledger as Capability>::NAME),
        "the error names the capability it refused: {error:?}"
    );
    assert!(
        error.message.contains("needy"),
        "and the tool it refused: {error:?}"
    );
}

#[tokio::test]
async fn a_registered_tool_is_served_without_a_refresh() {
    // `register` is not a listing: it hands over a value the process already holds, so a caller does not
    // have to refresh before the next turn to see its own tool.
    let mut registry = Registry::new();
    registry.register(says("local", "from this process"));

    assert_eq!(tool_names(&registry), ["local"]);
    assert!(registry.status().is_empty(), "a tool is not a source");
}

#[tokio::test]
async fn a_source_still_beats_a_tool_registered_after_the_refresh_that_listed_it() {
    // The other direction of the same rule: the snapshot's index is consulted first, so a `register`
    // that lands after the refresh cannot shadow the source even though its tool is newer.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("shared", "from the source")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;

    registry.register(says("shared", "from this process"));

    let set = CapSet::new();
    let answer = registry
        .call(&tool_name("shared"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "from the source");
    assert_eq!(registry.definitions()[0].description, "from the source");
}

#[tokio::test]
async fn a_source_added_after_a_refresh_serves_nothing_until_the_next_one() {
    // `add_source` changes what the next refresh asks, not what is serving: the snapshot's index has no
    // entry for it until a refresh lists it, and the process's tool is still the one that answers.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([
        says("remote-tool", "from the source"),
        says("local-tool", "from the source"),
    ]);
    let mut registry = Registry::new();
    registry.register(says("local-tool", "from this process"));
    registry.refresh().await;

    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    let set = CapSet::new();
    let answer = registry
        .call(&tool_name("local-tool"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "from this process");
    assert!(
        registry
            .call(&tool_name("remote-tool"), &set.view(), &empty_args())
            .await
            .is_err(),
        "a source that has not been listed serves nothing"
    );
    assert_eq!(registry.status()[0].listing, Listing::Never);

    registry.refresh().await;
    let answer = registry
        .call(&tool_name("local-tool"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "from the source");
    assert_eq!(tool_names(&registry), ["local-tool", "remote-tool"]);
}

#[tokio::test]
async fn a_refresh_reports_added_changed_and_removed_across_two_calls() {
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("alpha", "first"), says("beta", "first")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);

    let arrived = registry.refresh().await;
    assert_eq!(added(&arrived), ["alpha", "beta"]);
    assert!(changed(&arrived).is_empty() && removed(&arrived).is_empty());

    source.serves([says("alpha", "second"), says("gamma", "first")]);
    let refresh = registry.refresh().await;

    assert_eq!(added(&refresh), ["gamma"]);
    assert_eq!(changed(&refresh), ["alpha"]);
    assert_eq!(removed(&refresh), ["beta"]);
    assert_eq!(tool_names(&registry), ["alpha", "gamma"]);
}

#[tokio::test]
async fn a_refresh_that_lists_the_same_tools_says_nothing_changed() {
    // A tool written back unchanged is not a change: comparing definitions by value is what lets a
    // caller keep the prompt it built, even when the source hands back a new tool object.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("alpha", "the same")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;

    source.serves([says("alpha", "the same")]);
    let refresh = registry.refresh().await;
    assert!(refresh.is_empty(), "{refresh:?}");
}

#[tokio::test]
async fn a_source_reusing_the_same_tool_reports_a_changed_definition() {
    // A source may reuse one tool object whose definition is computed dynamically. Value
    // comparison must still notice the change rather than skipping the same `Arc`.
    let source = Arc::new(Controlled::new("remote"));
    let dynamic: Arc<dyn Tool> = Arc::new(Drifting {
        reads: Arc::new(AtomicU32::new(0)),
    });
    source.serves([Arc::clone(&dynamic)]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;

    source.serves([dynamic]);
    let refresh = registry.refresh().await;
    assert_eq!(changed(&refresh), ["drifting"]);
    assert!(
        added(&refresh).is_empty() && removed(&refresh).is_empty(),
        "{refresh:?}"
    );
}

#[tokio::test]
async fn a_refresh_waiting_on_a_source_does_not_gate_a_reader() {
    let gated = Arc::new(Gated {
        entered: AtomicBool::new(false),
        open: AtomicBool::new(false),
    });
    let mut registry = Registry::new();
    registry.register(says("local", "from this process"));
    registry.add_source(Arc::clone(&gated) as Arc<dyn Source>);

    let mut refresh = std::pin::pin!(registry.refresh());
    // One poll puts the refresh inside the source's `list`, where it waits on a gate only this test
    // opens. If the snapshot lock were held across that await, the read below would never return.
    assert!(
        poll_once(refresh.as_mut()).is_pending(),
        "the source gates the refresh"
    );
    assert!(
        gated.entered.load(Ordering::SeqCst),
        "the refresh reached the source"
    );

    assert_eq!(
        tool_names(&registry),
        ["local"],
        "a reader answers from the snapshot that is serving, not from the refresh in flight"
    );

    gated.open.store(true, Ordering::SeqCst);
    let report = refresh.await;
    assert_eq!(added(&report), ["remote"]);
    assert_eq!(tool_names(&registry), ["local", "remote"]);
}

#[tokio::test]
async fn a_clone_copies_the_snapshot_rather_than_sharing_it() {
    // A clone is a value: it starts out serving the same tools, and a refresh on the original is not a
    // refresh of it. Sharing the cell would share half a registry, not all of one.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("search", "the copy")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;
    let clone = registry.clone();

    source.serves([
        says("search", "the original's refresh"),
        says("fetch", "the original's refresh"),
    ]);
    registry.refresh().await;

    assert_eq!(
        tool_names(&clone),
        ["search"],
        "the clone keeps what it had and takes nothing the original found"
    );
    assert_eq!(tool_names(&registry), ["fetch", "search"]);

    let set = CapSet::new();
    let answer = clone
        .call(&tool_name("search"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(
        answer.as_text(),
        "the copy",
        "the clone's index kept the tool it copied, not the one the original now serves"
    );
    let answer = registry
        .call(&tool_name("search"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(answer.as_text(), "the original's refresh");
}

#[tokio::test]
async fn a_clone_that_adds_a_source_keeps_it_when_the_original_refreshes() {
    // The failure this guards: a clone that shared the snapshot but copied the source list lost its own
    // source's tools the moment the original refreshed — nothing on its report said so, and `status`
    // turned a listed source back into `Never`.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("search", "from the source")]);
    let mut registry = Registry::new();
    registry.register(says("local", "from this process"));
    let mut worker = registry.clone();
    worker.add_source(Arc::clone(&source) as Arc<dyn Source>);

    worker.refresh().await;
    registry.refresh().await;

    assert_eq!(tool_names(&worker), ["local", "search"]);
    assert_eq!(worker.status()[0].listing, Listing::Succeeded);
    assert_eq!(
        tool_names(&registry),
        ["local"],
        "the original never had the source, and gains nothing from the clone"
    );
    assert!(registry.status().is_empty());
}

#[tokio::test]
async fn a_source_whose_only_name_is_shadowed_serves_nothing_and_says_it_succeeded() {
    // `tools` counts what a source answers for, not what it listed: a source that answered fine and lost
    // its only name to a later source serves zero, and "succeeded with zero" is the honest report.
    let first = Arc::new(Controlled::new("first"));
    first.serves([says("shared", "from the first source")]);
    let second = Arc::new(Controlled::new("second"));
    second.serves([says("shared", "from the second source")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&first) as Arc<dyn Source>);
    registry.add_source(Arc::clone(&second) as Arc<dyn Source>);
    registry.refresh().await;

    let status = registry.status();
    assert_eq!(status[0].source, "first");
    assert_eq!(status[0].listing, Listing::Succeeded);
    assert_eq!(status[0].tools, 0, "counted after collisions");
    assert_eq!(status[1].tools, 1);
}

#[tokio::test]
async fn status_counts_each_sources_served_names_in_source_order() {
    let first = Arc::new(Controlled::new("first"));
    first.serves([
        says("alpha", "from the first source"),
        says("alpha-2", "from the first source"),
        says("beta", "from the first source"),
    ]);
    let second = Arc::new(Controlled::new("second"));
    second.serves([
        says("beta", "from the second source"),
        says("gamma", "from the second source"),
    ]);
    let mut registry = Registry::new();
    registry.register(says("local", "from this process"));
    registry.add_source(Arc::clone(&first) as Arc<dyn Source>);
    registry.add_source(Arc::clone(&second) as Arc<dyn Source>);
    registry.refresh().await;

    let status = registry.status();
    assert_eq!(
        status
            .iter()
            .map(|source| source.source.as_str())
            .collect::<Vec<_>>(),
        ["first", "second"],
        "status keeps source order"
    );
    assert_eq!(
        status[0].tools, 2,
        "beta moved to the later source, and the local tool is not a source's"
    );
    assert_eq!(
        status[1].tools, 2,
        "beta and gamma belong to the second source"
    );

    let clone = registry.clone();
    assert_eq!(
        clone.status()[0].tools,
        2,
        "a clone serves the same counted snapshot"
    );
    assert_eq!(clone.status()[1].tools, 2);
}

#[tokio::test]
async fn a_first_listing_that_declares_a_capability_serves_nothing() {
    // The refusal where there is no previous listing to keep: nothing is served, and the failure is still
    // reported at the call and later. A refusal that only showed up as a missing tool would be retried as
    // though a retry could help.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([
        says("search", "from the source"),
        Arc::new(Needy {
            calls: AtomicU32::new(0),
        }) as Arc<dyn Tool>,
    ]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);

    let refresh = registry.refresh().await;

    assert!(
        registry.definitions().is_empty(),
        "a refused first listing has nothing to keep"
    );
    assert!(
        refresh.is_empty(),
        "and nothing served changed, so there is no change to report"
    );
    assert_eq!(refresh.failed.len(), 1);
    assert_eq!(refresh.failed[0].source, "remote");
    assert_eq!(refresh.failed[0].error.kind, ErrorKind::Unsupported);

    let status = registry.status();
    assert!(
        matches!(&status[0].listing, Listing::Failed(_)),
        "{status:?}"
    );
    assert_eq!(status[0].tools, 0);
}

#[tokio::test]
async fn a_source_that_drops_a_name_hands_it_back_to_the_process() {
    // The other direction of a source taking a registered name: the process's tool was shadowed rather
    // than gone, so it is served again when the source stops offering that name.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("shared", "from the source")]);
    let mut registry = Registry::new();
    registry.register(says("shared", "from this process"));
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;
    assert_eq!(registry.definitions()[0].description, "from the source");

    source.serves(Vec::<Arc<dyn Tool>>::new());
    let refresh = registry.refresh().await;

    assert_eq!(
        registry.definitions()[0].description,
        "from this process",
        "the shadowed tool was there all along"
    );
    assert_eq!(
        removed(&refresh),
        ["shared"],
        "the source no longer serves it"
    );
    assert_eq!(added(&refresh), ["shared"], "the process does again");
    assert!(
        changed(&refresh).is_empty(),
        "a name that changed hands is not also a definition change"
    );
}

#[tokio::test]
async fn a_refresh_report_is_sorted_by_name_not_by_contributor() {
    // The first source offers the later name, so contributor order and name order disagree: a report a
    // program logs or diffs must be the stable one.
    let first = Arc::new(Controlled::new("first"));
    first.serves([says("zeta", "from the first source")]);
    let second = Arc::new(Controlled::new("second"));
    second.serves([says("alpha", "from the second source")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&first) as Arc<dyn Source>);
    registry.add_source(Arc::clone(&second) as Arc<dyn Source>);

    let refresh = registry.refresh().await;
    assert_eq!(added(&refresh), ["alpha", "zeta"]);

    first.serves(Vec::<Arc<dyn Tool>>::new());
    second.serves(Vec::<Arc<dyn Tool>>::new());
    let refresh = registry.refresh().await;
    assert_eq!(removed(&refresh), ["alpha", "zeta"]);
}

#[tokio::test]
async fn a_static_source_answers_on_refresh_and_not_before() {
    // `add_source` connects to nothing, even a source that cannot fail: the seam answers on `refresh`,
    // and a caller that added a list still decides when the next turn reads it.
    let mut registry = Registry::new();
    registry.add_source(Arc::new(Static::new(
        "plugins",
        [says("plugin", "from the plugin")],
    )));

    assert_eq!(registry.status()[0].listing, Listing::Never);
    assert!(registry.definitions().is_empty());

    let refresh = registry.refresh().await;
    assert_eq!(added(&refresh), ["plugin"]);
    assert_eq!(registry.status()[0].listing, Listing::Succeeded);
}

#[tokio::test]
async fn a_tool_the_index_found_runs_under_the_name_it_answered_with() {
    // The join a caller makes and this crate does not: `definitions()` feeds the index, and a name it
    // answers with is a name `call` accepts. Both halves are asserted, because an index that ranked a
    // catalogue the registry does not serve would still pass a test about ranking alone. The index is
    // boxed because that is how an application holds one — behind the trait, so the store can be
    // swapped without the caller changing — which is also what keeps the trait object-safe.
    let mut registry = Registry::new();
    registry.extend([
        says("deploy", "shipped") as Arc<dyn Tool>,
        says("rollback", "reverted"),
    ]);

    let index: Box<dyn ToolIndex> = Box::new(Lexical::new());
    let found = index
        .search(Query::new("deploy"), &registry.definitions())
        .await
        .unwrap();
    assert_eq!(found, [tool_name("deploy")]);

    let set = CapSet::new();
    let content = registry
        .call(&found[0], &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(content, Content::text("shipped"));
}

/// A tool that reads a capability inside `execute`, so a test can assert what binding arrived rather
/// than what the tool declared.
struct Reading;

#[async_trait]
impl Tool for Reading {
    fn definition(&self) -> crate::message::ToolDefinition {
        definition("reading")
    }

    fn needs(&self) -> &'static [CapabilitySlot] {
        &[<dyn Ledger as Capability>::SLOT]
    }

    async fn execute(
        &self,
        binding: Binding<'_>,
        _arguments: &ToolArguments,
    ) -> crate::error::Result<Content> {
        Ok(Content::text(
            binding.get::<dyn Ledger>()?.entries().to_string(),
        ))
    }
}

#[tokio::test]
async fn a_wrapped_tool_is_handed_the_binding_the_registry_narrowed() {
    // Written so a wrapper that rebuilt the binding fails it: `Binding::empty()` hands the inner tool
    // nothing and the call errors, and a wrapper that dropped the inner tool's `needs()` makes the
    // registry narrow to nothing, which fails the same way. A wrapper may neither widen that narrowing
    // nor lose it.
    let mut registry = Registry::new();
    registry.register(Arc::new(Described::new(
        Arc::new(Reading),
        "Read the ledger",
    )));
    let mut set = CapSet::new();
    set.provide::<dyn Ledger>(Arc::new(Notebook(5)));

    let content = registry
        .call(&tool_name("reading"), &set.view(), &empty_args())
        .await
        .unwrap();
    assert_eq!(
        content.as_text(),
        "5",
        "the inner tool read the capability it declared, through the binding this call granted"
    );
}

#[tokio::test]
async fn a_description_override_is_a_change_the_next_refresh_reports() {
    // `Refresh::changed` compares a `ToolDefinition` by value, so a wrapper a source starts listing is a
    // changed tool rather than the same one. That is also what invalidates a cached prompt prefix, which
    // is why the report carries it.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("readme", "shipped")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    let arrived = registry.refresh().await;
    assert_eq!(added(&arrived), ["readme"]);
    assert!(changed(&arrived).is_empty());

    source.serves([Arc::new(Described::new(
        says("readme", "shipped"),
        "Read a manifest at a path",
    )) as Arc<dyn Tool>]);
    let refresh = registry.refresh().await;

    assert_eq!(
        changed(&refresh),
        ["readme"],
        "the same name under a new description is a changed definition"
    );
    assert!(
        added(&refresh).is_empty() && removed(&refresh).is_empty(),
        "{refresh:?}"
    );
    assert_eq!(
        registry.definitions()[0].description,
        "Read a manifest at a path"
    );
}

#[tokio::test]
async fn a_description_override_moves_a_tool_in_a_search() {
    // The same fact from the other side: `Lexical` indexes the name and the description, so a tool the
    // index could not find becomes one it can without its name moving. An application tuning retrieval
    // is doing this on purpose.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([says("readme", "shipped")]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;

    let index = Lexical::new();
    assert!(
        index
            .search(Query::new("kubernetes"), &registry.definitions())
            .await
            .unwrap()
            .is_empty(),
        "the tool's own description says nothing about a manifest"
    );

    source.serves([Arc::new(Described::new(
        says("readme", "shipped"),
        "Read the kubernetes manifest at a path",
    )) as Arc<dyn Tool>]);
    registry.refresh().await;

    assert_eq!(
        index
            .search(Query::new("kubernetes"), &registry.definitions())
            .await
            .unwrap(),
        [tool_name("readme")],
        "the query reaches it once the description says what it is for"
    );
}

#[tokio::test]
async fn an_empty_description_leaves_a_tool_findable_only_by_its_name() {
    // The cost the type's doc states: a description reduced to nothing is a tool found by its name and
    // by no term that says what it is for. The prompt budget is bought with the retrieval, so the other
    // tool here still has its description and is found by it — without that control the miss below
    // would also pass on a catalogue nothing indexed.
    let source = Arc::new(Controlled::new("remote"));
    source.serves([
        Arc::new(Described::new(says("readme", "shipped"), "")) as Arc<dyn Tool>,
        says("report", "Write a report"),
    ]);
    let mut registry = Registry::new();
    registry.add_source(Arc::clone(&source) as Arc<dyn Source>);
    registry.refresh().await;

    let index = Lexical::new();
    async fn searched(index: &Lexical, registry: &Registry, text: &str) -> Vec<ToolName> {
        index
            .search(Query::new(text), &registry.definitions())
            .await
            .unwrap()
    }
    assert_eq!(registry.definitions()[0].description, "");
    assert_eq!(
        searched(&index, &registry, "readme").await,
        [tool_name("readme")],
        "the name is still indexed"
    );
    assert_eq!(
        searched(&index, &registry, "report").await,
        [tool_name("report")],
        "a description still finds the tool that has one"
    );
    assert!(
        searched(&index, &registry, "shipped").await.is_empty(),
        "and the description that was emptied matches nothing"
    );
}
