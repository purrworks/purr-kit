//! The tools a caller registers, the sources it asks, and the one place a call becomes an execution.
//!
//! A registry is what the application hands its own tools to, and what it points at the places other
//! tools come from. It answers four questions and no others: is there a tool by this name, did it
//! declare a capability this program can serve, what did it return, and what did each source say the
//! last time it was asked.
//!
//! # Why the binding is narrowed here
//!
//! A tool's `needs()` is a promise, and the registry is where it is kept: the binding handed to a tool
//! is narrowed to exactly the names that tool declared, even though the set holds more. A tool that did
//! not declare a name therefore cannot reach one, and the refusal happens by absence rather than by a
//! check the tool could be written to bypass.
//!
//! # Why a registry serves a snapshot
//!
//! Tools are read on every turn and listed again when the application decides to, and the two must not
//! be the same operation. [`definitions`](Registry::definitions), [`status`](Registry::status),
//! [`meta`](Registry::meta) and [`call`](Registry::call) read one `Arc` of what is serving, and
//! [`refresh`](Registry::refresh) builds the next snapshot outside the lock and swaps it in whole. A
//! source that takes a second to answer therefore delays the next prompt and never a reader, and a
//! query answers from one snapshot even if a refresh lands while it runs. A batch takes its snapshot
//! once when it begins, so a refresh landing between two calls replaces what the next batch sees
//! rather than mixing two catalogues into one batch.
//!
//! [`Clone`] copies that snapshot rather than sharing it. A clone starts out serving the same tools and
//! the two are independent afterwards: sharing the cell would be sharing half a registry, because a
//! refresh rebuilds it from the source list *this* registry holds, so a clone that added a source would
//! lose those tools the next time the original refreshed — with nothing on its own report saying so.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use async_trait::async_trait;

use crate::error::{Error, ErrorKind, Result};
use crate::message::{Content, ToolArguments, ToolCall, ToolDefinition, ToolName, ToolResult};
use crate::tracing::{Marked, Span, event, span};

use super::binding::Binding;
use super::capability::{Allow, CapSet, CapView, CapabilitySlot};
use super::progress::ToolProgressSink;
use super::refresh::{Listing, Refresh, SourceFailure, SourceStatus};
use super::source::Source;

/// The optional progress observer one call carries: its sink, and the call's id when a batch
/// dispatched it.
///
/// Keeping the two together makes the invariant structural: a call id cannot exist without a sink.
#[derive(Clone, Copy)]
struct Observer<'a> {
    call_id: Option<&'a str>,
    sink: &'a dyn ToolProgressSink,
}

/// Advisory, execution-relevant metadata.
///
/// Every field is a claim, and the default is the conservative claim: a tool that declares nothing
/// is assumed to mutate state (`mutates_state: true`), so a caller does not retry it, and to have no
/// timeout of its own (`self_timeout: false`), so a supervisor imposes one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToolMeta {
    /// Calls per minute this tool can sustain. Absent means no claim.
    ///
    /// An integer, not a float: a claim that compares and serialises is not a place for rounding.
    pub rate_limit_per_minute: Option<u32>,
    /// Whether it changes state beyond returning a result.
    pub mutates_state: bool,
    /// Whether it already bounds its own execution time, so a supervisor need not impose one.
    pub self_timeout: bool,
}

impl Default for ToolMeta {
    fn default() -> Self {
        Self {
            rate_limit_per_minute: None,
            mutates_state: true,
            self_timeout: false,
        }
    }
}

/// One tool an application offers.
#[async_trait]
pub trait Tool: Send + Sync {
    /// What the model is told it accepts.
    ///
    /// The name is the registry's key: it is what a caller asks for by name, so it must not change
    /// while the tool is registered. `Described` replaces a tool's description and deliberately
    /// cannot replace its name for the same reason.
    fn definition(&self) -> ToolDefinition;

    /// The capabilities it will read, by slot. Declaring nothing is what makes a tool testable with
    /// no scaffolding at all.
    ///
    /// A slot is a name **and** the type that declared it, so a tool states the type it reads and not a
    /// string that has to match one: a set that carries the name under another type is refused at
    /// assembly rather than at the downcast, and the error says which type is there.
    ///
    /// A tool that a [`Source`] lists must declare nothing, because a capability is a handle into this
    /// process and a tool that answers from somewhere else cannot be given one: the registry refuses
    /// such a listing rather than narrowing the handle — see [`Source::list`].
    fn needs(&self) -> &'static [CapabilitySlot] {
        &[]
    }

    /// Advisory metadata.
    fn meta(&self) -> ToolMeta {
        ToolMeta::default()
    }

    /// Run one call.
    ///
    /// `arguments` is the object a model produced, already checked to be one: a tool decodes it into
    /// its own type and does not re-decide whether the text was JSON. `Err` is the natural authoring
    /// style, because a dispatcher turns every failure into content the model reads — the error text
    /// is the recovery information.
    ///
    /// # Errors
    ///
    /// The tool could not do the work.
    async fn execute(&self, binding: Binding<'_>, arguments: &ToolArguments) -> Result<Content>;
}

/// The tools one caller assembled, and what is serving now.
///
/// The schedule of a refresh is the caller's: a timer, a signal, a check before each turn or a user
/// pressing a key are all policies of the application, and a library that owned a thread would be
/// owning a runtime. Nothing here retries either — a source below the seam owns its own reconnection.
///
/// A clone is a copy: it starts out serving the same tools, and after that the two registries are
/// independent, so a refresh on one is not a refresh of the other. `register`, `extend` and `add_source`
/// take `&mut self` because editing one registry is not an edit to another.
pub struct Registry {
    /// The tools this process holds. What `register` and `extend` fill.
    ///
    /// Kept apart from the sources rather than wrapped in one: a tool here is published the moment it is
    /// registered, with no listing to await and no name to invent for it, and it is the first
    /// contributor — so a source added later replaces a tool of the same name, which is the rule for
    /// every other pair of contributors too.
    local: Local,
    /// The sources asked on refresh, in the order they were added.
    sources: Vec<Arc<dyn Source>>,
    /// What is serving, and what each source last said.
    snapshot: Arc<RwLock<Arc<Snapshot>>>,
}

impl Registry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            local: Local::default(),
            sources: Vec::new(),
            snapshot: Arc::new(RwLock::new(Arc::new(Snapshot::default()))),
        }
    }

    /// Register a tool, replacing any tool **this process registered** with the same name.
    ///
    /// Replacing rather than appending: two tools answering to one name would make dispatch depend on
    /// registration order, and the model only ever sees one definition per name.
    ///
    /// A source takes precedence over it. The process's own tools are the first contributor and a
    /// source's are added after, so a source that lists this name is the one served — whether it was
    /// added before or after this call. A caller therefore cannot shadow a source's tool from here, and
    /// that is the stated order rather than an accident: the order of sources is the one fact that
    /// decides a collision, and it does not also depend on when `register` happened to be called. A
    /// source that should not offer a name filters it out of `list`, where the decision is visible next
    /// to the transport that produced it.
    ///
    /// Published immediately, unlike a source's tools: this tool is a value the caller holds, so there
    /// is nothing to ask and nothing to wait for.
    pub fn register(&mut self, tool: Arc<dyn Tool>) -> &mut Self {
        self.local.insert(tool);
        self
    }

    /// Register every tool in a collection, with the same replacement rule as [`Registry::register`].
    ///
    /// The shape an assembly takes: tools arrive from several places, and a loop that called
    /// `register` would be the same three lines in every application.
    pub fn extend(&mut self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> &mut Self {
        for tool in tools {
            self.register(tool);
        }
        self
    }

    /// Add a source, to be read on the next [`refresh`](Registry::refresh) and not before.
    ///
    /// Nothing is listed here. A connection, a handshake and a first listing are slow, fallible, and
    /// belong to a caller that is ready for them — which is the same reason `refresh` is the only
    /// asynchronous operation on this type. Until it is called, the source's status is
    /// [`Listing::Never`], which is not the same fact as a source that listed nothing, and it has no
    /// entry in the snapshot's name index: adding a source changes what the next refresh will ask, not
    /// what this one serves.
    pub fn add_source(&mut self, source: Arc<dyn Source>) -> &mut Self {
        self.sources.push(source);
        self
    }

    /// Ask every source, swap in what they answer, and report what changed.
    ///
    /// Sources are asked in the order they were added, one at a time, because that order decides name
    /// collisions: asking them concurrently would make "which source answers to this name" depend on
    /// which network was quicker. Waiting one after another is a real cost when two sources are slow,
    /// and it is the caller's to remove rather than this type's: the crate owns no runtime and will not
    /// pick one, while a source that fronts several servers can join them itself, below the seam, where
    /// its own transport and its own runtime already are.
    ///
    /// A source that cannot be listed keeps the tools it served before and is reported in
    /// [`Refresh::failed`]. A first-time failure serves nothing from it and says so. A source that
    /// answered and was refused — a tool it offered declared a capability — lands there the same way,
    /// because the attempt produced nothing usable: `failed` is about this attempt rather than about
    /// reachability, and a refusal reported only as a missing tool would be retried as though a retry
    /// could help. Either way the answer is visible twice: at this call, and in
    /// [`status`](Registry::status) until a later refresh replaces it — absence is never silent, because
    /// a tool that quietly stops existing is a conversation that breaks for a reason nobody can see.
    ///
    /// Two concurrent refreshes both build and the later swap wins, and because each source's answer is
    /// captured at its own moment, a swap can also put an older listing over a newer one for one source.
    /// That is left to heal on the next refresh rather than prevented here: ordering two callers who both
    /// asked is a sequence number kept for a race the caller created.
    ///
    /// The report is about source listings: tools added or replaced through [`register`](Registry::register)
    /// or [`extend`](Registry::extend) are published immediately and are not named in the report.
    pub async fn refresh(&self) -> Refresh {
        // A span rather than an event: the fact is the interval, and a refresh that takes eight
        // seconds because one source's network is slow is invisible in `Refresh`, which names what
        // changed rather than how long asking took.
        let _refresh: Span = span!(
            "tools.refresh",
            sources = crate::tracing::debug(self.sources.len())
        );
        // Read before anything is awaited, so the report describes one attempt against one starting
        // point.
        let previous = self.snapshot();

        // Built outside the lock: a source takes as long as its transport does, and holding the write
        // lock across that await would make every reader of `definitions` wait on a network.
        let mut entries = Vec::with_capacity(self.sources.len());
        for (index, source) in self.sources.iter().enumerate() {
            // One source's own latency, which `status` reports as a state rather than a duration: a
            // server that answers in nine hundred milliseconds is working, and is what makes a refresh
            // unusable.
            let marked = Marked::now();
            let answer = source.list().await;
            if let Ok(listed) = &answer {
                event!(
                    info,
                    parent: &_refresh,
                    source = crate::tracing::display(source.name()),
                    tools = crate::tracing::debug(listed.len()),
                    millis = marked.millis(),
                    "tools.source.listed"
                );
            }
            entries.push(match answer {
                Ok(tools) => match declared_nothing(&tools) {
                    Ok(()) => Entry {
                        source: source.name().to_owned(),
                        listing: Listing::Succeeded,
                        listed: tools,
                    },
                    Err(error) => carried(previous.entries.get(index), source, error),
                },
                Err(error) => carried(previous.entries.get(index), source, error),
            });
        }

        let next = Snapshot::new(entries);
        let refresh = difference(&self.local, &previous, &next);
        // Swapped in whole, so a reader either sees the snapshot it was reading or the new one and never
        // a half-built catalogue.
        self.replace(next);
        refresh
    }

    /// Every definition, in name order.
    #[must_use]
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        let snapshot = self.snapshot();
        // Sorted by name, because what is served is keyed by name: two identical configurations produce
        // identical prompts whatever order they were registered in. A prompt whose tool order changes
        // between runs is a cache miss and a diff nobody can explain.
        serving(&self.local, &snapshot)
            .into_values()
            .map(|(_, tool)| tool.definition())
            .collect()
    }

    /// The tools whose declared needs the set cannot satisfy.
    ///
    /// The construction-time check: a caller compares this with what it assembled, so a deployment gap
    /// is reported once rather than discovered by a model whose call failed for no visible reason. A
    /// capability the set carries under another type is one of these — the tool cannot be served, and
    /// [`CapSet::unsatisfied`] says which type holds the name. The tools counted are the ones serving,
    /// which is what a call can reach.
    #[must_use]
    pub fn unsatisfied(&self, capabilities: &CapSet) -> Vec<ToolName> {
        let snapshot = self.snapshot();
        serving(&self.local, &snapshot)
            .into_iter()
            .filter(|(_, (_, tool))| !capabilities.unsatisfied(tool.needs()).is_empty())
            .map(|(name, _)| name)
            .collect()
    }

    /// Where every source stands: its name, its last listing, and how many names it serves.
    ///
    /// Read after a refresh, this is the answer to "why is that tool missing" without replaying logs: a
    /// source that answered and offered nothing, one that has never been asked, and one that could not
    /// be reached are three different lines.
    #[must_use]
    pub fn status(&self) -> Vec<SourceStatus> {
        let snapshot = self.snapshot();
        self.sources
            .iter()
            .enumerate()
            .map(|(index, source)| {
                let entry = snapshot.entries.get(index);
                SourceStatus {
                    source: entry
                        .map_or_else(|| source.name().to_owned(), |entry| entry.source.clone()),
                    listing: entry.map_or(Listing::Never, |entry| entry.listing.clone()),
                    // The snapshot's index already merged collisions in source order and only holds
                    // tools a source owns; the process's own tools cannot change a source's count, so
                    // counting the snapshot directly avoids cloning the whole serving map here.
                    tools: snapshot
                        .served
                        .values()
                        .filter(|(owner, _)| *owner == Owner::Source(index))
                        .count(),
                }
            })
            .collect()
    }

    /// Run a batch of calls, answering every one of them.
    ///
    /// Sequential, in the order the calls arrived. Concurrency is a caller's decision — this crate has
    /// no runtime and will not pick one — but the order of the answers is not negotiable: a model's
    /// tool messages correspond to its calls, and a reordering is a conversation that no longer lines
    /// up.
    ///
    /// Every call resolves from the snapshot serving when the batch began, so a refresh that lands
    /// between two calls does not mix two catalogues into the same batch.
    ///
    /// A call that cannot run becomes a [`ToolResult`] with `is_error` set — an unknown name, a
    /// capability this caller does not carry, a tool that failed. Returning an error for the batch
    /// instead would hide the calls that did work, and the model reads results rather than status
    /// codes.
    pub async fn call_batch(
        &self,
        calls: &[ToolCall],
        capabilities: &CapView<'_>,
    ) -> Vec<ToolResult> {
        self.dispatch_batch(calls, capabilities, None).await
    }

    /// Run a batch of calls, reporting each call's progress to a sink.
    ///
    /// Sequential and in the order received, exactly like [`call_batch`](Registry::call_batch),
    /// including resolving every call from the snapshot the batch began with. Each call's binding
    /// carries `progress`, and every part it emits names the tool and the call's id as `Some(call.id)`.
    /// A call that cannot run produces no progress; one that fails keeps the progress it emitted
    /// before failing and becomes a [`ToolResult`] with `is_error` set.
    pub async fn call_batch_with_progress(
        &self,
        calls: &[ToolCall],
        capabilities: &CapView<'_>,
        progress: &dyn ToolProgressSink,
    ) -> Vec<ToolResult> {
        self.dispatch_batch(calls, capabilities, Some(progress))
            .await
    }

    /// What a tool claims about itself.
    ///
    /// `None` only when no tool answers to the name; a served tool always has a meta, and one that
    /// declared nothing carries the conservative default: it may mutate state, has no timeout of its
    /// own, and claims no rate limit. The registry does not act on these: a rate limit is a caller's
    /// limiter to enforce, and `mutates_state` is a caller's decision about whether a retry is safe.
    #[must_use]
    pub fn meta(&self, name: &str) -> Option<ToolMeta> {
        // A string no `ToolName` can hold is a name no tool can be registered under.
        let name = ToolName::new(name).ok()?;
        let snapshot = self.snapshot();
        self.resolve(&snapshot, &name).map(|tool| tool.meta())
    }

    /// Run one call by name.
    ///
    /// # Errors
    ///
    /// No tool has that name, the tool declared a capability this caller does not carry, or the tool
    /// itself failed.
    pub async fn call(
        &self,
        name: &ToolName,
        capabilities: &CapView<'_>,
        arguments: &ToolArguments,
    ) -> Result<Content> {
        let snapshot = self.snapshot();
        self.dispatch(&snapshot, name, capabilities, arguments, None)
            .await
    }

    /// Run one call by name, reporting the progress the tool emits to a sink.
    ///
    /// The same call as [`call`](Registry::call), except that the tool's [`Binding::progress`] carries
    /// `progress`: every part it emits arrives with this tool's name and `call_id: None`. Progress is
    /// observational, so it is never added to the returned [`Content`]; an unknown tool or an
    /// unsatisfied capability is refused before the tool runs and reports no progress.
    ///
    /// # Errors
    ///
    /// No tool has that name, the tool declared a capability this caller does not carry, or the tool
    /// itself failed. Progress emitted before a failure is kept.
    pub async fn call_with_progress(
        &self,
        name: &ToolName,
        capabilities: &CapView<'_>,
        arguments: &ToolArguments,
        progress: &dyn ToolProgressSink,
    ) -> Result<Content> {
        let snapshot = self.snapshot();
        self.dispatch(
            &snapshot,
            name,
            capabilities,
            arguments,
            Some(Observer {
                call_id: None,
                sink: progress,
            }),
        )
        .await
    }

    /// The shared path of every call: resolve, check the declared needs, narrow, and run.
    ///
    /// The capability check lives here once rather than in each public entry point, and resolving
    /// before the check is what keeps a refused call from reaching the tool or reporting progress.
    async fn dispatch(
        &self,
        snapshot: &Snapshot,
        name: &ToolName,
        capabilities: &CapView<'_>,
        arguments: &ToolArguments,
        observer: Option<Observer<'_>>,
    ) -> Result<Content> {
        // The one thing a `ToolResult` cannot say: how long the tool ran. A call that answered in two
        // seconds and one that answered in two minutes both arrive as content the model reads.
        let _call: Span = span!("tool.call", tool = name.as_str());
        // Resolved and taken out of the snapshot before the await: an `Arc` is a value, so the lock is
        // released here and a refresh that lands while the tool runs replaces the snapshot rather than
        // waiting for the call.
        let tool = self.resolve(snapshot, name).ok_or_else(|| {
            Error::new(ErrorKind::NotFound, format!("no tool named {name}")).at("tool")
        })?;

        // A tool that declared a capability the caller does not carry is a gap in the assembly. Handing
        // it a binding anyway would let it answer as though the capability were merely empty. The list
        // says which kind of gap each one is: a capability nothing was provided under, a capability this
        // caller did not declare, and a name provided by another type are not the same fact.
        //
        // `needs()` is read once so the check and the narrowing speak about the same declaration.
        let needs = tool.needs();
        let unmet = capabilities.unsatisfied(needs);
        if !unmet.is_empty() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "{name} needs {}, which this caller cannot serve",
                    unmet
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
            .at("tool"));
        }

        let allow = Allow::of(needs);
        let narrowed = capabilities.narrowed(&allow);
        let binding = match observer {
            Some(observer) => {
                Binding::with_progress(narrowed, name, observer.call_id, observer.sink)
            }
            None => Binding::new(narrowed),
        };
        tool.execute(binding, arguments).await
    }

    /// Run a batch by the same path as [`call`](Registry::call), with an optional sink.
    ///
    /// A call's id is passed only when a sink is attached: an old `call_batch` has no observer for a
    /// progress event, so its binding stays as inert as one assembled with [`Binding::new`].
    async fn dispatch_batch(
        &self,
        calls: &[ToolCall],
        capabilities: &CapView<'_>,
        progress: Option<&dyn ToolProgressSink>,
    ) -> Vec<ToolResult> {
        // One snapshot for the whole batch: a refresh that lands while one call runs must not change
        // which tool a later call in the same batch resolves to.
        let snapshot = self.snapshot();
        let mut results = Vec::with_capacity(calls.len());
        for call in calls {
            let observer = progress.map(|sink| Observer {
                call_id: Some(call.id.as_str()),
                sink,
            });
            let result = match self
                .dispatch(
                    &snapshot,
                    &call.name,
                    capabilities,
                    &call.arguments,
                    observer,
                )
                .await
            {
                Ok(content) => ToolResult::ok(&call.id, content),
                Err(error) => ToolResult::failed(&call.id, error.to_string()),
            };
            results.push(result);
        }
        results
    }

    /// The tool a name refers to, when something serves it.
    ///
    /// Two lookups in the order [`serving`] states the precedence: the snapshot's index of what the
    /// sources serve first, then the process's own index. A source therefore beats a tool registered
    /// before or after the refresh that listed it, and a later source is already the name's only
    /// claimant in the snapshot's index.
    ///
    /// Private, and owned rather than borrowed: a reference cannot outlive the lock, and an `Arc` handed
    /// to a caller would be a way to run a tool while skipping the declared-needs check and the
    /// narrowing that [`call`](Registry::call) exists to perform. `call`, `meta` and `definitions`
    /// answer every question a caller had for a tool.
    fn resolve(&self, snapshot: &Snapshot, name: &ToolName) -> Option<Arc<dyn Tool>> {
        snapshot
            .served
            .get(name)
            .map(|(_, tool)| Arc::clone(tool))
            .or_else(|| self.local.by_name.get(name).cloned())
    }

    /// The snapshot that is serving.
    fn snapshot(&self) -> Arc<Snapshot> {
        // Poison carries no information here: the value is a single `Arc` replaced whole, so a panic
        // while holding the write lock cannot leave a half-built snapshot behind. Refusing to read would
        // turn one panicked caller into a permanently broken one.
        Arc::clone(
            &self
                .snapshot
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }

    fn replace(&self, snapshot: Snapshot) {
        *self
            .snapshot
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Arc::new(snapshot);
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Registry {
    /// A copy: it starts out serving the same tools, and the two registries are independent afterwards.
    ///
    /// The snapshot is deep-cloned rather than shared. Sharing the cell would share half a registry: a
    /// refresh rebuilds the snapshot from the source list *this* registry holds, so a clone that added a
    /// source would lose those tools the next time the original refreshed, and `status` would turn that
    /// source back into [`Listing::Never`] without a [`Refresh`] ever saying a tool went away.
    fn clone(&self) -> Self {
        let snapshot = self.snapshot();
        Self {
            local: self.local.clone(),
            sources: self.sources.clone(),
            snapshot: Arc::new(RwLock::new(Arc::new(Snapshot::clone(&snapshot)))),
        }
    }
}

impl std::fmt::Debug for Registry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Registry")
            .field(
                "tools",
                &self
                    .definitions()
                    .iter()
                    .map(|definition| &definition.name)
                    .collect::<Vec<_>>(),
            )
            .field(
                "sources",
                &self
                    .sources
                    .iter()
                    .map(|source| source.name())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// What is serving at one moment: what each source said, by the index it was added at, and the name
/// index over what those listings serve.
#[derive(Clone, Default)]
struct Snapshot {
    /// One entry per source that has been asked, in the order the sources are consulted.
    ///
    /// An entry is pushed when a refresh reaches a source, and a source added after the last refresh has
    /// none — which is why an absent entry reads as [`Listing::Never`] rather than as an empty listing.
    entries: Vec<Entry>,
    /// What the sources serve, one tool per name, merged in the order they are consulted.
    ///
    /// Built by [`Snapshot::new`], which [`Registry::refresh`] calls: a successful refresh builds it
    /// from the new listings, and a failed one builds it from the previous listings that kept serving.
    /// The process's own tools are not here — [`Local::by_name`] indexes those — so a source entry wins
    /// a name without overwriting a registered tool that is still there.
    served: BTreeMap<ToolName, (Owner, Arc<dyn Tool>)>,
}

impl Snapshot {
    /// The snapshot for a refresh, and the index over what its sources serve.
    ///
    /// The sources are inserted in the order they were asked, and each listing in the order the source
    /// gave, so a later contributor replaces an earlier one under the same name — the same order
    /// [`serving`] applies to the whole catalogue.
    fn new(entries: Vec<Entry>) -> Self {
        let mut served: BTreeMap<ToolName, (Owner, Arc<dyn Tool>)> = BTreeMap::new();
        for (index, entry) in entries.iter().enumerate() {
            for tool in &entry.listed {
                served.insert(
                    tool.definition().name.clone(),
                    (Owner::Source(index), Arc::clone(tool)),
                );
            }
        }
        Self { entries, served }
    }
}

/// The tools this process registered, indexed by the name each answers to.
///
/// One map rather than a vector beside it: a vector would need a second rule to stay in step with
/// this one, and a name is already what a tool is registered under, so the map is the whole fact.
/// Insertion is the only writer, and replacing a name replaces the tool with it — a stale entry here
/// would run the tool a later `register` replaced. The order a `BTreeMap` iterates in is name order,
/// which is also the order `definitions()` answers in.
#[derive(Clone, Default)]
struct Local {
    /// The values [`Registry::register`] and [`Registry::extend`] were handed, by name.
    by_name: BTreeMap<ToolName, Arc<dyn Tool>>,
}

impl Local {
    /// Add a tool, replacing one registered under the same name.
    fn insert(&mut self, tool: Arc<dyn Tool>) {
        self.by_name.insert(tool.definition().name, tool);
    }
}

/// One source's last answer.
#[derive(Clone)]
struct Entry {
    /// The name the source gave when it was asked.
    source: String,
    /// What the attempt came back with.
    listing: Listing,
    /// The tools it last listed. Carried across a failure, so a blip does not erase them.
    listed: Vec<Arc<dyn Tool>>,
}

/// Which contributor serves a name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Owner {
    /// The tools this process registered.
    Process,
    /// The source at this index in the registry's list.
    Source(usize),
}

/// The tools serving right now, one per name, and which contributor answers for each.
///
/// Keyed by name, so two identical configurations produce the same list in the same order, and later
/// contributors replace earlier ones: two tools answering to one name would make dispatch depend on
/// order, so the order is stated here rather than left to whichever was read first. The process's tools
/// are inserted first and the snapshot's index after, which is what makes a source beat a registered
/// tool; the snapshot's index already holds one entry per name, so the last source that listed a name is
/// the one it carries.
fn serving(local: &Local, snapshot: &Snapshot) -> BTreeMap<ToolName, (Owner, Arc<dyn Tool>)> {
    let mut served: BTreeMap<ToolName, (Owner, Arc<dyn Tool>)> = BTreeMap::new();
    for (name, tool) in &local.by_name {
        served.insert(name.clone(), (Owner::Process, Arc::clone(tool)));
    }
    for (name, (owner, tool)) in &snapshot.served {
        served.insert(name.clone(), (*owner, Arc::clone(tool)));
    }
    served
}

/// The entry a source keeps when this attempt failed: what it served last time, and why it could not be
/// asked now.
fn carried(previous: Option<&Entry>, source: &Arc<dyn Source>, error: Error) -> Entry {
    Entry {
        source: source.name().to_owned(),
        listing: Listing::Failed(error),
        listed: previous
            .map(|entry| entry.listed.clone())
            .unwrap_or_default(),
    }
}

/// Whether a listing may be served at all.
///
/// A capability is a handle into this process, and a source's tools reach it from somewhere else, so the
/// registry refuses a tool that declares one instead of narrowing a handle to a second process — a
/// boundary that runs anyway is the silent downgrade this crate does not do. The listing is refused
/// whole: a source that cannot be believed about one of its tools is not believed about the rest, and
/// the previous listing keeps serving, exactly as it does for a source that could not be reached.
fn declared_nothing(tools: &[Arc<dyn Tool>]) -> Result<()> {
    for tool in tools {
        let needs = tool.needs();
        if !needs.is_empty() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "{} declares {}, and a tool a source lists cannot be given a capability: a \
                     capability is a handle into this process",
                    tool.definition().name,
                    needs
                        .iter()
                        .map(CapabilitySlot::name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
            .at("tool"));
        }
    }
    Ok(())
}

/// What changed between two snapshots.
///
/// Reported per contributor rather than per name. A name a later source has taken over is one the
/// earlier source no longer serves, so it appears in both `removed` and `added`: what changed is who
/// answers to it, and the snapshot serves one tool under that name before and after. A caller that
/// rebuilds its prompt over the report pays a rebuild and learns nothing false; one that watched for a
/// name disappearing sees a name that is still callable, which is the safe direction to be wrong in.
///
/// Only source-owned tools are compared by definition. A process tool is published immediately rather
/// than swapped by a refresh, so its owner never changes here and its definition is not read: a
/// dynamic definition would otherwise report `changed` on every refresh and deep-copy every local
/// tool for a report that says nothing. A source-owned tool is always compared by value, even when
/// the listing returns the same `Arc`: a source may reuse a tool object whose definition has since
/// changed, and pointer identity would hide that change from a cached prompt.
fn difference(local: &Local, previous: &Snapshot, next: &Snapshot) -> Refresh {
    let before = serving(local, previous);
    let after = serving(local, next);

    let mut failed: Vec<SourceFailure> = next
        .entries
        .iter()
        .filter_map(|entry| match &entry.listing {
            Listing::Failed(error) => Some(SourceFailure {
                source: entry.source.clone(),
                error: error.clone(),
            }),
            Listing::Never | Listing::Succeeded => None,
        })
        .collect();
    failed.sort_by(|left, right| left.source.cmp(&right.source));
    let mut refresh = Refresh {
        failed,
        ..Refresh::default()
    };

    for (name, (owner, tool)) in &after {
        match before.get(name) {
            None => refresh.added.push(name.clone()),
            Some((before_owner, _)) if before_owner != owner => refresh.added.push(name.clone()),
            Some((_, before_tool))
                if matches!(owner, Owner::Process) && Arc::ptr_eq(before_tool, tool) => {}
            Some((_, before_tool))
                if matches!(owner, Owner::Source(_))
                    && before_tool.definition() != tool.definition() =>
            {
                refresh.changed.push(name.clone());
            }
            Some(_) => {}
        }
    }

    for (name, (owner, _)) in &before {
        match after.get(name) {
            None => refresh.removed.push(name.clone()),
            Some((after_owner, _)) if after_owner != owner => refresh.removed.push(name.clone()),
            Some(_) => {}
        }
    }

    refresh
}
