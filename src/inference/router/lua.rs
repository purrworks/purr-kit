//! The Lua routing policy, behind `router-lua`.
//!
//! The script runs in a sandboxed Lua 5.4 state that loads only the pure standard libraries
//! (`string`, `table`, `math` and `utf8` plus the base functions) and removes the base library's
//! file, loader and protected-call entry points (`pcall`, `xpcall`). The `string` pattern-matching
//! functions (`find`, `match`, `gmatch`, `gsub`) are removed because they run natively in C, where
//! the instruction hook cannot preempt their backtracking. There is no `os`, `io`, `package`,
//! `debug` or network surface, and no Rust callback, credential or store crosses into Lua: the
//! script sees one table of plain data — including a safe request summary with kind, requested
//! output, unique input `PartKind`s, option ids, `max_output_tokens` and measurements, never message
//! contents or credential values. Unsigned measurements that fit in a Lua integer are integers;
//! values above `i64::MAX` are exact base-10 strings so no value is rounded through `f64`. The script
//! returns `nil` or
//! `{ provider = "...", model = "...", operation = "..." }`.
//!
//! `nil` asks for the router's default selection only when the call already fixes an operation
//! (`embed` or `decide`); a generation result must name an operation or fail closed. Script errors,
//! invalid returns, unknown operations and selections naming an unregistered or unsupported target
//! are errors, so a broken script fails the call closed rather than letting a weaker default answer
//! it.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use mlua::chunk::ChunkMode;
use mlua::{Function, HookTriggers, Lua, LuaOptions, MultiValue, StdLib, Table, Value, VmState};

use super::classifier::RoutingRequest;
use super::policy::{RouteContext, RoutingPolicy};
use super::route::{RouteCandidate, RouteDecision};
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{Capabilities, ModelRef, Operation};
use crate::message::PartKind;

/// Default memory ceiling for the Lua VM, in bytes.
const DEFAULT_MEMORY_LIMIT_BYTES: usize = 16 * 1024 * 1024;
/// Default VM instruction budget for one route call (and the top-level load).
const DEFAULT_INSTRUCTION_LIMIT: u64 = 1_000_000;
/// How many VM instructions execute between hook checks.
const HOOK_INTERVAL: u32 = 100;
/// How deeply a classification value may nest before conversion into Lua refuses it.
///
/// A fixed ceiling keeps a deeply nested JSON value from exhausting the Rust stack while the
/// classification is translated.
const MAX_JSON_DEPTH: usize = 128;

/// Resource limits applied to a [`LuaPolicy`]'s VM.
///
/// Both limits are required to be positive: zero would make execution either unbounded or
/// impossible, which is not a usable configuration. A policy's own default is
/// [`LuaLimits::default`]; pass another value to [`LuaPolicy::with_limits`] to tune it.
///
/// # What the instruction budget bounds
///
/// The instruction hook counts Lua bytecode instructions. A call into the C standard library is a
/// single Lua call from the VM's point of view: its implementation runs natively and the hook
/// cannot interrupt it. The pattern-matching functions (`string.find`, `string.match`,
/// `string.gmatch`, `string.gsub`) are removed from the VM because their matcher can backtrack for
/// a long time without returning to Lua. Other library calls (`string.rep`, `string.format`,
/// `table.*`, `utf8.*`) still execute natively; the memory ceiling and the size of their inputs
/// bound them, not the instruction hook. Treat a policy script as trusted configuration, keep both
/// limits conservative, and do not feed unbounded caller-controlled strings into the context a
/// script processes.
///
/// Exhausting the budget also marks the VM exhausted: even an error caught by a protected call
/// cannot resume execution, and every later call to the policy fails closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LuaLimits {
    /// Maximum memory the VM may allocate, in bytes.
    pub memory_bytes: usize,
    /// Maximum VM instructions one script load or `route` call may execute.
    ///
    /// Counts Lua bytecode only; see the type documentation for native library calls.
    pub instructions: u64,
}

impl Default for LuaLimits {
    fn default() -> Self {
        Self {
            memory_bytes: DEFAULT_MEMORY_LIMIT_BYTES,
            instructions: DEFAULT_INSTRUCTION_LIMIT,
        }
    }
}

impl LuaLimits {
    /// Build a validated limit pair.
    ///
    /// # Errors
    ///
    /// Either limit is zero.
    pub fn new(memory_bytes: usize, instructions: u64) -> Result<Self> {
        let limits = Self {
            memory_bytes,
            instructions,
        };
        limits.validate()?;
        Ok(limits)
    }

    fn validate(&self) -> Result<()> {
        if self.memory_bytes == 0 {
            return Err(Error::invalid("a Lua memory limit must be positive").at("limits"));
        }
        if self.instructions == 0 {
            return Err(Error::invalid("a Lua instruction limit must be positive").at("limits"));
        }
        Ok(())
    }

    /// How many hook checks correspond to the instruction limit.
    fn hook_budget(&self) -> u64 {
        self.instructions.div_ceil(u64::from(HOOK_INTERVAL)).max(1)
    }
}

/// Globals removed from the VM even though the loaded library set does not install them, and the base
/// functions that reach files, load code, print, run the collector or catch errors around the hook.
const DENIED_GLOBALS: [&str; 14] = [
    "os",
    "io",
    "package",
    "debug",
    "dofile",
    "loadfile",
    "load",
    "loadstring",
    "require",
    "print",
    "warn",
    "collectgarbage",
    "pcall",
    "xpcall",
];

/// `string` library functions removed because their native pattern matcher can run unboundedly
/// between two Lua instructions, so the instruction hook cannot stop a pathological pattern.
const DENIED_STRING_FUNCTIONS: [&str; 4] = ["find", "match", "gmatch", "gsub"];

/// A [`RoutingPolicy`] implemented by a Lua script defining `route(ctx)`.
///
/// The script is compiled and its top-level chunk runs once in [`LuaPolicy::new`], so a syntax error
/// or a missing `route` function is refused where the policy is built. Each call builds the context
/// table, invokes `route`, and validates the returned table strictly; no hot reload or watcher
/// exists, so changing the policy means building another one. The VM loads only the pure libraries
/// and removes file, loader, protected-call (`pcall`, `xpcall`) and native pattern-matching entry
/// points. It has a configurable memory ceiling and an instruction budget per script run
/// ([`LuaLimits`]), so a looping or allocation-heavy script fails closed instead of blocking the
/// caller; once the budget is exhausted the VM stays exhausted and every later call fails closed.
/// The instruction budget covers Lua bytecode only — native C library calls are not preempted by
/// the hook; see [`LuaLimits`] for those limits and what a policy script should avoid. The `send`
/// feature makes the VM and its function handles `Send + Sync`; the policy keeps them behind a mutex
/// so the per-call budget cannot race.
pub struct LuaPolicy {
    inner: Mutex<LuaState>,
    budget: Arc<AtomicU64>,
    exhausted: Arc<AtomicBool>,
    budget_steps: u64,
}

struct LuaState {
    // `route` drops before `lua` so its weak handle never outlives the state it refers to.
    route: Function,
    lua: Lua,
}

impl LuaPolicy {
    /// Build a policy from a Lua script defining a global function `route(ctx)`.
    ///
    /// # Errors
    ///
    /// The Lua state could not be created, the script has a syntax or load-time runtime error, or it
    /// does not define `route` as a function.
    pub fn new(script: impl Into<String>) -> Result<Self> {
        Self::with_limits(script, LuaLimits::default())
    }

    /// Build a policy with explicit memory and instruction limits.
    ///
    /// # Errors
    ///
    /// A limit is zero, the Lua state could not be created, the script has a syntax or load-time
    /// runtime error, or it does not define `route` as a function.
    pub fn with_limits(script: impl Into<String>, limits: LuaLimits) -> Result<Self> {
        limits.validate()?;
        let budget_steps = limits.hook_budget();
        let script = script.into();
        let lua = Lua::new_with(
            StdLib::STRING | StdLib::TABLE | StdLib::MATH | StdLib::UTF8,
            LuaOptions::default(),
        )
        .map_err(|error| {
            Error::invalid(format!("could not create the Lua routing state: {error}")).at("script")
        })?;
        lua.set_memory_limit(limits.memory_bytes).map_err(|error| {
            Error::invalid(format!("could not set the Lua memory limit: {error}")).at("limits")
        })?;
        let budget = Arc::new(AtomicU64::new(budget_steps));
        let exhausted = Arc::new(AtomicBool::new(false));
        let hook_budget = Arc::clone(&budget);
        let hook_exhausted = Arc::clone(&exhausted);
        lua.set_hook(
            HookTriggers::new().every_nth_instruction(HOOK_INTERVAL),
            move |_lua, _debug| {
                if hook_exhausted.load(Ordering::Relaxed) {
                    return Err(instruction_limit_error());
                }
                let remaining = hook_budget.load(Ordering::Relaxed);
                if remaining <= 1 {
                    hook_exhausted.store(true, Ordering::Relaxed);
                    return Err(instruction_limit_error());
                }
                hook_budget.store(remaining - 1, Ordering::Relaxed);
                Ok(VmState::Continue)
            },
        )
        .map_err(|error| {
            Error::invalid(format!(
                "could not install the Lua instruction limit: {error}"
            ))
            .at("limits")
        })?;

        let globals = lua.globals();
        for name in DENIED_GLOBALS {
            globals.set(name, Value::Nil).map_err(|error| {
                Error::invalid(format!("could not remove Lua global {name:?}: {error}"))
                    .at("script")
            })?;
        }
        let string: Table = globals.get("string").map_err(|error| {
            Error::invalid(format!("could not read the Lua string library: {error}")).at("script")
        })?;
        for name in DENIED_STRING_FUNCTIONS {
            string.set(name, Value::Nil).map_err(|error| {
                Error::invalid(format!(
                    "could not remove Lua string function {name:?}: {error}"
                ))
                .at("script")
            })?;
        }

        let loaded = lua
            .load(&script)
            .set_mode(ChunkMode::Text)
            .set_name("router-policy")
            .exec();
        if exhausted.load(Ordering::Relaxed) {
            return Err(instruction_limit_failure());
        }
        loaded.map_err(|error| {
            Error::invalid(format!("the Lua routing script failed to load: {error}")).at("script")
        })?;

        let route: Value = globals.get("route").map_err(|error| {
            Error::invalid(format!("could not read the Lua route function: {error}")).at("script")
        })?;
        let Value::Function(route) = route else {
            return Err(Error::invalid(format!(
                "the Lua routing script must define route(ctx) as a function, found {}",
                route.type_name()
            ))
            .at("script"));
        };

        Ok(Self {
            inner: Mutex::new(LuaState { route, lua }),
            budget,
            exhausted,
            budget_steps,
        })
    }
}

impl std::fmt::Debug for LuaPolicy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("LuaPolicy").finish_non_exhaustive()
    }
}

impl RoutingPolicy for LuaPolicy {
    fn choose(&self, context: &RouteContext<'_>) -> Result<Option<RouteDecision>> {
        let state = self
            .inner
            .lock()
            .map_err(|_| Error::internal("the Lua routing state lock is poisoned").at("script"))?;
        if self.exhausted.load(Ordering::Relaxed) {
            return Err(instruction_limit_failure());
        }
        self.budget.store(self.budget_steps, Ordering::Relaxed);
        let argument = context_table(&state.lua, context)?;
        let returned = state.route.call(argument);
        if self.exhausted.load(Ordering::Relaxed) {
            return Err(instruction_limit_failure());
        }
        let returned: MultiValue = returned.map_err(policy_failure)?;
        if returned.len() > 1 {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a Lua routing script must return at most one value",
            )
            .at("decision"));
        }
        match returned.into_iter().next() {
            None | Some(Value::Nil) => {
                if context.operation.is_some() {
                    Ok(None)
                } else {
                    Err(super::missing_generation_operation())
                }
            }
            Some(Value::Table(table)) => {
                let decision = decision_from_table(table)?;
                validate_against_candidates(&decision, context)?;
                Ok(Some(decision))
            }
            Some(other) => Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "a Lua routing script must return nil or a table with provider, model and operation, got {}",
                    other.type_name()
                ),
            )
            .at("decision")),
        }
    }
}

/// Convert one runtime or context-building failure into the crate's error vocabulary.
fn policy_failure(error: mlua::Error) -> Error {
    Error::internal(format!("the Lua routing policy failed: {error}")).at("script")
}

/// The Lua error a hook raises once the instruction budget is spent or the state is exhausted.
fn instruction_limit_error() -> mlua::Error {
    mlua::Error::RuntimeError("the Lua routing script exceeded its instruction limit".to_owned())
}

/// The crate error an exhausted VM reports, whether or not the Lua error was caught.
fn instruction_limit_failure() -> Error {
    Error::internal("the Lua routing script exceeded its instruction limit").at("script")
}

/// Build the table a Lua policy's `route(ctx)` receives.
fn context_table(lua: &Lua, context: &RouteContext<'_>) -> Result<Table> {
    let table = lua.create_table().map_err(policy_failure)?;
    table
        .set("hint", context.model_hint)
        .map_err(policy_failure)?;

    let candidates = lua.create_table().map_err(policy_failure)?;
    for (index, candidate) in context.candidates.iter().enumerate() {
        let entry = candidate_table(lua, candidate)?;
        candidates
            .raw_set(index + 1, entry)
            .map_err(policy_failure)?;
    }
    table
        .set("candidates", candidates)
        .map_err(policy_failure)?;

    if let Some(operation) = context.operation {
        table
            .set("operation", operation.wire_name())
            .map_err(policy_failure)?;
    }

    let request = request_table(lua, context.request)?;
    table.set("request", request).map_err(policy_failure)?;

    if let Some(classification) = context.classification {
        let value = json_to_lua(lua, classification.value())?;
        table.set("classification", value).map_err(policy_failure)?;
    }
    Ok(table)
}

/// Build the safe request summary a Lua policy sees: shapes and counts, never contents or values.
///
/// `max_output_tokens` and measurement values are Lua integers when they fit in `i64`; a `u64`
/// measurement above `i64::MAX` is an exact decimal string so no precision is lost.
fn request_table(lua: &Lua, request: RoutingRequest<'_>) -> Result<Table> {
    let table = lua.create_table().map_err(policy_failure)?;
    let (kind, output, options, max_output_tokens, measurement) = match request {
        RoutingRequest::Generate(request) => (
            "generate",
            Some(request.output.unwrap_or(PartKind::Text)),
            &request.options,
            request.max_output_tokens,
            request.measurement,
        ),
        RoutingRequest::Embed(request) => {
            ("embed", None, &request.options, None, request.measurement)
        }
        RoutingRequest::Decide(request) => {
            ("decide", None, &request.options, None, request.measurement)
        }
    };
    table.set("kind", kind).map_err(policy_failure)?;
    if let Some(output) = output {
        table
            .set("output", output.wire_name())
            .map_err(policy_failure)?;
    }
    table
        .set(
            "inputs",
            wire_names(lua, &super::eligibility::unique_input_kinds(request))?,
        )
        .map_err(policy_failure)?;
    let option_ids: Vec<&str> = options.ids().collect();
    table
        .set("options", string_array(lua, &option_ids)?)
        .map_err(policy_failure)?;
    if let Some(max_output_tokens) = max_output_tokens {
        table
            .set(
                "max_output_tokens",
                lua_u64(lua, u64::from(max_output_tokens))?,
            )
            .map_err(policy_failure)?;
    }
    let measurement_table = lua.create_table().map_err(policy_failure)?;
    if let Some(input_tokens) = measurement.input_tokens {
        measurement_table
            .set("input_tokens", lua_u64(lua, input_tokens)?)
            .map_err(policy_failure)?;
    }
    if let Some(max_input_bytes) = measurement.max_input_bytes {
        measurement_table
            .set("max_input_bytes", lua_u64(lua, max_input_bytes)?)
            .map_err(policy_failure)?;
    }
    table
        .set("measurement", measurement_table)
        .map_err(policy_failure)?;
    Ok(table)
}

/// Convert a `u64` into a Lua value without losing precision.
///
/// Values that fit in Lua's signed 64-bit integer remain numbers; larger values become their exact
/// base-10 string so a script never sees a rounded value.
fn lua_u64(lua: &Lua, value: u64) -> Result<Value> {
    match i64::try_from(value) {
        Ok(value) => Ok(Value::Integer(value)),
        Err(_) => Ok(Value::String(
            lua.create_string(value.to_string())
                .map_err(policy_failure)?,
        )),
    }
}

/// One array of strings for Lua.
fn string_array(lua: &Lua, values: &[&str]) -> Result<Table> {
    let table = lua.create_table().map_err(policy_failure)?;
    for (index, value) in values.iter().enumerate() {
        table.raw_set(index + 1, *value).map_err(policy_failure)?;
    }
    Ok(table)
}

fn candidate_table(lua: &Lua, candidate: &RouteCandidate) -> Result<Table> {
    let table = lua.create_table().map_err(policy_failure)?;
    table
        .set("provider", candidate.provider.as_str())
        .map_err(policy_failure)?;
    table
        .set("model", candidate.model.as_str())
        .map_err(policy_failure)?;
    table
        .set("name", candidate.name.as_str())
        .map_err(policy_failure)?;
    table
        .set("description", candidate.description.as_str())
        .map_err(policy_failure)?;
    table
        .set("score", candidate.score)
        .map_err(policy_failure)?;
    let capabilities = capabilities_table(lua, &candidate.capabilities)?;
    table
        .set("capabilities", capabilities)
        .map_err(policy_failure)?;
    Ok(table)
}

/// Expose capabilities as plain arrays and flags so a script can read `c.capabilities.operations`.
fn capabilities_table(lua: &Lua, capabilities: &Capabilities) -> Result<Table> {
    let table = lua.create_table().map_err(policy_failure)?;
    table
        .set("inputs", wire_names(lua, &capabilities.inputs)?)
        .map_err(policy_failure)?;
    table
        .set("outputs", wire_names(lua, &capabilities.outputs)?)
        .map_err(policy_failure)?;
    table
        .set("operations", wire_names(lua, &capabilities.operations)?)
        .map_err(policy_failure)?;
    if let Some(dimensions) = capabilities.embedding_dimensions {
        table
            .set("embedding_dimensions", dimensions)
            .map_err(policy_failure)?;
    }
    table
        .set("hosted_web_search", capabilities.hosted_web_search)
        .map_err(policy_failure)?;
    Ok(table)
}

/// The snake_case spelling a capability shares with the wire.
///
/// Borrowing the static name avoids serialising each value into an owned `serde_json::Value` just to
/// copy its string into Lua. A test pins every variant against its serde spelling so the two cannot
/// drift.
trait WireName {
    /// The capability's wire spelling.
    fn wire_name(&self) -> &'static str;
}

impl WireName for PartKind {
    fn wire_name(&self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::File => "file",
            Self::Data => "data",
            Self::ToolCall => "tool_call",
            Self::ToolResult => "tool_result",
            Self::Reasoning => "reasoning",
        }
    }
}

impl WireName for Operation {
    fn wire_name(&self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Transcribe => "transcribe",
            Self::Speech => "speech",
            Self::Image => "image",
            Self::Video => "video",
            Self::Embed => "embed",
            Self::Decide => "decide",
        }
    }
}

/// One sequence of capability names as a Lua array, in declaration order.
fn wire_names<T: WireName>(lua: &Lua, values: &[T]) -> Result<Table> {
    let table = lua.create_table().map_err(policy_failure)?;
    for (index, value) in values.iter().enumerate() {
        table
            .raw_set(index + 1, value.wire_name())
            .map_err(policy_failure)?;
    }
    Ok(table)
}

/// Convert a classification value into the Lua data its policy inspects.
fn json_to_lua(lua: &Lua, value: &serde_json::Value) -> Result<Value> {
    json_to_lua_at(lua, value, 0)
}

/// Convert one value at its nesting depth, refusing past [`MAX_JSON_DEPTH`].
fn json_to_lua_at(lua: &Lua, value: &serde_json::Value, depth: usize) -> Result<Value> {
    if depth > MAX_JSON_DEPTH {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("a JSON classification is nested deeper than {MAX_JSON_DEPTH} levels"),
        )
        .at("classification"));
    }
    match value {
        serde_json::Value::Null => Ok(Value::Nil),
        serde_json::Value::Bool(boolean) => Ok(Value::Boolean(*boolean)),
        serde_json::Value::Number(number) => {
            if let Some(integer) = number.as_i64() {
                return Ok(Value::Integer(integer));
            }
            if let Some(unsigned) = number.as_u64() {
                return match i64::try_from(unsigned) {
                    Ok(integer) => Ok(Value::Integer(integer)),
                    Err(_) => Ok(Value::Number(unsigned as f64)),
                };
            }
            let float = number.as_f64().ok_or_else(|| {
                Error::internal("a JSON classification number could not be represented in Lua")
                    .at("classification")
            })?;
            Ok(Value::Number(float))
        }
        serde_json::Value::String(text) => Ok(Value::String(
            lua.create_string(text).map_err(policy_failure)?,
        )),
        serde_json::Value::Array(items) => {
            let table = lua.create_table().map_err(policy_failure)?;
            for (index, item) in items.iter().enumerate() {
                let converted = json_to_lua_at(lua, item, depth + 1)?;
                table
                    .raw_set(index + 1, converted)
                    .map_err(policy_failure)?;
            }
            Ok(Value::Table(table))
        }
        serde_json::Value::Object(map) => {
            let table = lua.create_table().map_err(policy_failure)?;
            for (key, item) in map {
                let converted = json_to_lua_at(lua, item, depth + 1)?;
                table
                    .raw_set(key.as_str(), converted)
                    .map_err(policy_failure)?;
            }
            Ok(Value::Table(table))
        }
    }
}

/// Read a script's returned table strictly: exactly `provider`, `model` and `operation`.
fn decision_from_table(table: Table) -> Result<RouteDecision> {
    let mut provider: Option<String> = None;
    let mut model: Option<String> = None;
    let mut operation: Option<Operation> = None;

    for pair in table.pairs::<Value, Value>() {
        let (key, value) = pair.map_err(policy_failure)?;
        let Value::String(key) = key else {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "a Lua routing decision must use string keys, got {}",
                    key.type_name()
                ),
            )
            .at("decision"));
        };
        let key = key.to_str().map_err(|_| {
            Error::new(
                ErrorKind::Unusable,
                "a Lua routing decision has a non-UTF-8 key",
            )
            .at("decision")
        })?;
        match key.as_ref() {
            "provider" => provider = Some(required_string(&value, "provider")?),
            "model" => model = Some(required_string(&value, "model")?),
            "operation" => operation = Some(operation_from_value(&value)?),
            other => {
                return Err(Error::new(
                    ErrorKind::Unusable,
                    format!("a Lua routing decision has an unexpected field {other:?}"),
                )
                .at("decision"));
            }
        }
    }

    let provider = provider.ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "a Lua routing decision needs a provider",
        )
        .at("provider")
    })?;
    if provider.trim().is_empty() {
        return Err(Error::new(
            ErrorKind::Unusable,
            "a Lua routing decision named an empty provider",
        )
        .at("provider"));
    }
    let model = model.ok_or_else(|| {
        Error::new(ErrorKind::Unusable, "a Lua routing decision needs a model").at("model")
    })?;
    let model = ModelRef::new(model).map_err(|error| {
        Error::new(
            ErrorKind::Unusable,
            format!(
                "a Lua routing decision named an invalid model: {}",
                error.message
            ),
        )
        .at("model")
    })?;
    let operation = operation.ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            "a Lua routing decision needs an operation",
        )
        .at("operation")
    })?;
    Ok(RouteDecision {
        provider,
        model,
        operation,
    })
}

/// Parse one operation spelled by its wire name.
fn operation_from_value(value: &Value) -> Result<Operation> {
    let text = required_string(value, "operation")?;
    operation_from_wire_name(&text).ok_or_else(|| {
        Error::new(
            ErrorKind::Unusable,
            format!("a Lua routing decision named an unknown operation {text:?}"),
        )
        .at("operation")
    })
}

/// The inverse of [`WireName::wire_name`] for the operation vocabulary.
fn operation_from_wire_name(name: &str) -> Option<Operation> {
    match name {
        "chat" => Some(Operation::Chat),
        "transcribe" => Some(Operation::Transcribe),
        "speech" => Some(Operation::Speech),
        "image" => Some(Operation::Image),
        "video" => Some(Operation::Video),
        "embed" => Some(Operation::Embed),
        "decide" => Some(Operation::Decide),
        _ => None,
    }
}

fn required_string(value: &Value, field: &str) -> Result<String> {
    match value {
        Value::String(text) => text.to_str().map(|text| text.to_owned()).map_err(|_| {
            Error::new(
                ErrorKind::Unusable,
                format!("a Lua routing decision's {field} is not UTF-8"),
            )
            .at(field)
        }),
        other => Err(Error::new(
            ErrorKind::Unusable,
            format!(
                "a Lua routing decision's {field} must be a string, got {}",
                other.type_name()
            ),
        )
        .at(field)),
    }
}

/// Validate the choice against the candidates the router offered, so the policy fails closed even when
/// used directly and the router's own check agrees with it.
fn validate_against_candidates(decision: &RouteDecision, context: &RouteContext<'_>) -> Result<()> {
    let candidates = context.candidates;
    if !candidates
        .iter()
        .any(|candidate| candidate.provider == decision.provider)
    {
        return Err(Error::new(
            ErrorKind::NotFound,
            format!("no provider named {:?} is registered", decision.provider),
        )
        .at("provider"));
    }
    let candidate = candidates
        .iter()
        .find(|candidate| {
            candidate.provider == decision.provider && candidate.model == decision.model
        })
        .ok_or_else(|| {
            Error::new(
                ErrorKind::UnknownModel,
                format!(
                    "no route target for model {} on provider {:?} is registered",
                    decision.model, decision.provider
                ),
            )
            .at("model")
        })?;
    if let Some(fixed) = context.operation {
        if decision.operation != fixed {
            return Err(Error::unsupported(format!(
                "a {fixed:?} call cannot use operation {:?}",
                decision.operation
            ))
            .at("operation"));
        }
        if !candidate.capabilities.supports(fixed) {
            return Err(Error::unsupported(format!(
                "route target {} on provider {:?} does not serve operation {fixed:?}",
                decision.model, decision.provider
            ))
            .at("capabilities"));
        }
        return Ok(());
    }

    let requested_output = match context.request {
        RoutingRequest::Generate(request) => request.output.unwrap_or(PartKind::Text),
        RoutingRequest::Embed(_) | RoutingRequest::Decide(_) => PartKind::Text,
    };
    let Some(output) = super::eligibility::generation_output(decision.operation) else {
        return Err(Error::unsupported(format!(
            "operation {:?} is not a generation operation",
            decision.operation
        ))
        .at("operation"));
    };
    if output != requested_output {
        return Err(Error::unsupported(format!(
            "operation {:?} produces {output:?}, but this request asks for {requested_output:?}",
            decision.operation
        ))
        .at("operation"));
    }
    if !candidate.capabilities.supports(decision.operation) {
        return Err(Error::unsupported(format!(
            "route target {} on provider {:?} does not serve operation {:?}",
            decision.model, decision.provider, decision.operation
        ))
        .at("operation"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;
    use crate::inference::router::RoutingClassification;
    use crate::inference::{
        DecisionRequest, EmbedRequest, Lifecycle, Limits, ModelRequest, Operation, ProviderOptions,
        RequestMeasurement, RoutingRequest,
    };
    use crate::message::{Content, MediaSource, Message, Part, PartKind};

    #[derive(Debug)]
    struct TestOption;

    impl ProviderOptions for TestOption {
        const ID: &'static str = "test/option";
    }

    fn candidates() -> Vec<RouteCandidate> {
        vec![
            RouteCandidate {
                provider: "cheap".to_owned(),
                model: ModelRef::new("vendor/small").unwrap(),
                name: "small".to_owned(),
                description: "a quick model for short questions".to_owned(),
                score: 2.5,
                capabilities: Capabilities {
                    inputs: vec![PartKind::Text],
                    outputs: vec![PartKind::Text],
                    operations: vec![Operation::Chat, Operation::Embed, Operation::Transcribe],
                    embedding_dimensions: Some(768),
                    hosted_web_search: false,
                },
                limits: Limits::default(),
                lifecycle: Lifecycle::default(),
            },
            RouteCandidate {
                provider: "strong".to_owned(),
                model: ModelRef::new("vendor/large").unwrap(),
                name: "large".to_owned(),
                description: "a careful model for hard problems".to_owned(),
                score: 0.0,
                capabilities: Capabilities {
                    inputs: vec![PartKind::Text],
                    outputs: vec![PartKind::Text],
                    operations: vec![Operation::Chat],
                    embedding_dimensions: None,
                    hosted_web_search: true,
                },
                limits: Limits::default(),
                lifecycle: Lifecycle::default(),
            },
        ]
    }

    fn media_candidate() -> RouteCandidate {
        RouteCandidate {
            provider: "media".to_owned(),
            model: ModelRef::new("vendor/media").unwrap(),
            name: "media".to_owned(),
            description: "a model for every operation".to_owned(),
            score: 1.0,
            capabilities: Capabilities {
                inputs: vec![PartKind::Text, PartKind::Image],
                outputs: vec![
                    PartKind::Text,
                    PartKind::Image,
                    PartKind::Audio,
                    PartKind::Video,
                ],
                operations: vec![
                    Operation::Chat,
                    Operation::Transcribe,
                    Operation::Speech,
                    Operation::Image,
                    Operation::Video,
                    Operation::Embed,
                    Operation::Decide,
                ],
                embedding_dimensions: Some(4),
                hosted_web_search: false,
            },
            limits: Limits::default(),
            lifecycle: Lifecycle::default(),
        }
    }

    fn choose(script: &str) -> Result<Option<RouteDecision>> {
        let policy = LuaPolicy::new(script)?;
        let candidates = candidates();
        policy.choose(&RouteContext {
            model_hint: "hard problem",
            candidates: &candidates,
            operation: None,
            request: RoutingRequest::Generate(&ModelRequest::default()),
            classification: None,
        })
    }

    #[test]
    fn the_wire_names_match_the_serde_spelling_of_every_variant() {
        for kind in PartKind::all() {
            assert_eq!(
                serde_json::to_value(kind).unwrap(),
                serde_json::Value::String(kind.wire_name().to_owned()),
                "{kind:?} drifted from its wire spelling"
            );
        }
        for operation in Operation::all() {
            assert_eq!(
                serde_json::to_value(operation).unwrap(),
                serde_json::Value::String(operation.wire_name().to_owned()),
                "{operation:?} drifted from its wire spelling"
            );
            assert_eq!(
                operation_from_wire_name(operation.wire_name()),
                Some(*operation),
                "{operation:?} is missing from the Lua operation parser"
            );
        }
    }

    #[test]
    fn a_valid_table_selects_provider_model_and_operation() {
        let decision = choose(
            r#"function route(ctx)
                return {
                    provider = "strong",
                    model = "vendor/large",
                    operation = "chat",
                }
            end"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            decision,
            RouteDecision {
                provider: "strong".to_owned(),
                model: ModelRef::new("vendor/large").unwrap(),
                operation: Operation::Chat,
            }
        );
    }

    #[test]
    fn nil_keeps_the_default_only_for_a_fixed_operation() {
        let policy = LuaPolicy::new("function route(ctx) return nil end").unwrap();
        let candidates = candidates();
        let decision = policy
            .choose(&RouteContext {
                model_hint: "x",
                candidates: &candidates,
                operation: Some(Operation::Embed),
                request: RoutingRequest::Generate(&ModelRequest::default()),
                classification: None,
            })
            .unwrap();
        assert_eq!(decision, None);

        let error = choose("function route(ctx) return nil end").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("operation"), "{error:?}");
    }

    #[test]
    fn the_context_carries_hint_candidates_scores_and_capabilities() {
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                local c = ctx.candidates[1]
                assert(ctx.hint == "hard problem")
                assert(c.provider == "cheap")
                assert(c.model == "vendor/small")
                assert(c.name == "small")
                assert(c.description == "a quick model for short questions")
                assert(c.score == 2.5)
                assert(c.capabilities.embedding_dimensions == 768)
                assert(c.capabilities.operations[1] == "chat")
                assert(c.capabilities.operations[2] == "embed")
                assert(c.capabilities.inputs[1] == "text")
                assert(c.capabilities.outputs[1] == "text")
                assert(c.capabilities.hosted_web_search == false)
                assert(ctx.candidates[2].score == 0)
                assert(ctx.candidates[2].capabilities.hosted_web_search == true)
                assert(ctx.classification == nil)
                assert(ctx.operation == nil)
                return { provider = "cheap", model = "vendor/small", operation = "chat" }
            end"#,
        )
        .unwrap();
        let candidates = candidates();
        let decision = policy
            .choose(&RouteContext {
                model_hint: "hard problem",
                candidates: &candidates,
                operation: None,
                request: RoutingRequest::Generate(&ModelRequest::default()),
                classification: None,
            })
            .unwrap()
            .unwrap();
        assert_eq!(decision.operation, Operation::Chat);
    }

    #[test]
    fn the_classification_table_is_visible_to_the_script() {
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                assert(ctx.classification.intent == "code")
                assert(ctx.classification.confidence == 0.9)
                assert(ctx.classification.tags[1] == "rust")
                if ctx.classification.intent == "code" then
                    return {
                        provider = "strong",
                        model = "vendor/large",
                        operation = "chat",
                    }
                end
                return {
                    provider = "cheap",
                    model = "vendor/small",
                    operation = "chat",
                }
            end"#,
        )
        .unwrap();
        let classification = RoutingClassification::new(serde_json::json!({
            "intent": "code",
            "confidence": 0.9,
            "tags": ["rust"],
        }));
        let candidates = candidates();
        let decision = policy
            .choose(&RouteContext {
                model_hint: "write rust",
                candidates: &candidates,
                operation: None,
                request: RoutingRequest::Generate(&ModelRequest::default()),
                classification: Some(&classification),
            })
            .unwrap()
            .unwrap();
        assert_eq!(decision.provider, "strong");
        assert_eq!(decision.model.as_str(), "vendor/large");
    }

    #[test]
    fn a_script_can_weight_filter_and_randomise_with_its_own_logic() {
        // Filtering by capability and operation and choosing with `math.random` is the script's own
        // policy: the crate ships no weight table or sampler for it. Two eligible candidates make
        // the random choice non-trivial.
        let policy = LuaPolicy::new(
            r#"math.randomseed(42)
            function route(ctx)
                assert(ctx.operation == "embed")
                local eligible = {}
                for _, candidate in ipairs(ctx.candidates) do
                    local embeds = false
                    for _, op in ipairs(candidate.capabilities.operations) do
                        if op == "embed" then embeds = true end
                    end
                    if embeds and candidate.score > 0 then
                        table.insert(eligible, candidate)
                    end
                end
                assert(#eligible == 2)
                local picked = eligible[math.random(#eligible)]
                return {
                    provider = picked.provider,
                    model = picked.model,
                    operation = "embed",
                }
            end"#,
        )
        .unwrap();
        let mut candidates = candidates();
        candidates.push(RouteCandidate {
            provider: "secondary".to_owned(),
            model: ModelRef::new("vendor/medium").unwrap(),
            name: "medium".to_owned(),
            description: "a balanced model".to_owned(),
            score: 1.5,
            capabilities: Capabilities {
                inputs: vec![PartKind::Text],
                outputs: vec![PartKind::Text],
                operations: vec![Operation::Chat, Operation::Embed],
                embedding_dimensions: None,
                hosted_web_search: false,
            },
            limits: Limits::default(),
            lifecycle: Lifecycle::default(),
        });
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..64 {
            let decision = policy
                .choose(&RouteContext {
                    model_hint: "anything",
                    operation: Some(Operation::Embed),
                    request: RoutingRequest::Generate(&ModelRequest::default()),
                    candidates: &candidates,
                    classification: None,
                })
                .unwrap()
                .unwrap();
            seen.insert(decision.provider);
        }
        assert_eq!(
            seen.into_iter().collect::<Vec<_>>(),
            vec!["cheap".to_owned(), "secondary".to_owned()],
            "the seeded random path must choose among both eligible candidates"
        );
    }

    #[test]
    fn the_operation_is_visible_to_the_script() {
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                assert(ctx.operation == "transcribe")
                return {
                    provider = "cheap",
                    model = "vendor/small",
                    operation = "transcribe",
                }
            end"#,
        )
        .unwrap();
        let candidates = candidates();
        let decision = policy
            .choose(&RouteContext {
                model_hint: "audio",
                operation: Some(Operation::Transcribe),
                request: RoutingRequest::Generate(&ModelRequest::default()),
                candidates: &candidates,
                classification: None,
            })
            .unwrap()
            .unwrap();
        assert_eq!(decision.model.as_str(), "vendor/small");
        assert_eq!(decision.operation, Operation::Transcribe);
    }

    #[test]
    fn a_direct_choice_must_serve_the_context_operation() {
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                return {
                    provider = "strong",
                    model = "vendor/large",
                    operation = "embed",
                }
            end"#,
        )
        .unwrap();
        let candidates = candidates();
        let error = policy
            .choose(&RouteContext {
                model_hint: "hard problem",
                operation: Some(Operation::Embed),
                request: RoutingRequest::Generate(&ModelRequest::default()),
                candidates: &candidates,
                classification: None,
            })
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("capabilities"), "{error:?}");
    }

    #[test]
    fn a_lua_policy_selects_generation_operations_from_the_request_output() {
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                assert(ctx.request.kind == "generate")
                if ctx.request.output == "image" then
                    return { provider = "media", model = "vendor/media", operation = "image" }
                end
                if ctx.request.output == "audio" then
                    return { provider = "media", model = "vendor/media", operation = "speech" }
                end
                if ctx.request.output == "video" then
                    return { provider = "media", model = "vendor/media", operation = "video" }
                end
                return { provider = "media", model = "vendor/media", operation = "transcribe" }
            end"#,
        )
        .unwrap();
        let candidates = vec![media_candidate()];
        for (output, expected) in [
            (None, Operation::Transcribe),
            (Some(PartKind::Text), Operation::Transcribe),
            (Some(PartKind::Image), Operation::Image),
            (Some(PartKind::Audio), Operation::Speech),
            (Some(PartKind::Video), Operation::Video),
        ] {
            let request = ModelRequest {
                output,
                ..ModelRequest::default()
            };
            let decision = policy
                .choose(&RouteContext {
                    model_hint: "anything",
                    candidates: &candidates,
                    operation: None,
                    request: RoutingRequest::Generate(&request),
                    classification: None,
                })
                .unwrap()
                .unwrap();
            assert_eq!(decision.operation, expected, "output {output:?}");
        }
    }

    #[test]
    fn a_lua_operation_must_match_the_request_candidate_and_fixed_operation() {
        let candidates = vec![media_candidate()];
        let choose_with =
            |script: &str, operation: Option<Operation>, request: RoutingRequest<'_>| {
                LuaPolicy::new(script).unwrap().choose(&RouteContext {
                    model_hint: "anything",
                    candidates: &candidates,
                    operation,
                    request,
                    classification: None,
                })
            };

        let image_request = ModelRequest {
            output: Some(PartKind::Image),
            ..ModelRequest::default()
        };
        let error = choose_with(
            r#"function route(ctx)
                return { provider = "media", model = "vendor/media", operation = "chat" }
            end"#,
            None,
            RoutingRequest::Generate(&image_request),
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("operation"), "{error:?}");

        let error = choose_with(
            r#"function route(ctx)
                return { provider = "media", model = "vendor/media", operation = "embed" }
            end"#,
            None,
            RoutingRequest::Generate(&ModelRequest::default()),
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("operation"), "{error:?}");

        let error = choose_with(
            r#"function route(ctx)
                return { provider = "media", model = "vendor/media", operation = "chat" }
            end"#,
            Some(Operation::Embed),
            RoutingRequest::Embed(&EmbedRequest::default()),
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("operation"), "{error:?}");

        let limited = vec![RouteCandidate {
            capabilities: Capabilities {
                inputs: vec![PartKind::Text],
                outputs: vec![PartKind::Text],
                operations: vec![Operation::Chat],
                embedding_dimensions: None,
                hosted_web_search: false,
            },
            ..media_candidate()
        }];
        let error = LuaPolicy::new(
            r#"function route(ctx)
                return { provider = "media", model = "vendor/media", operation = "transcribe" }
            end"#,
        )
        .unwrap()
        .choose(&RouteContext {
            model_hint: "anything",
            candidates: &limited,
            operation: None,
            request: RoutingRequest::Generate(&ModelRequest::default()),
            classification: None,
        })
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unsupported, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("operation"), "{error:?}");
    }

    #[test]
    fn the_lua_request_summary_is_safe_and_sufficient_to_choose_an_operation() {
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                assert(ctx.request.kind == "generate")
                assert(ctx.request.output == "image")
                assert(#ctx.request.inputs == 2)
                assert(ctx.request.inputs[1] == "text")
                assert(ctx.request.inputs[2] == "image")
                assert(ctx.request.options[1] == "test/option")
                assert(#ctx.request.options == 1)
                assert(ctx.request.max_output_tokens == 64)
                assert(math.type(ctx.request.measurement.input_tokens) == "integer")
                assert(ctx.request.measurement.input_tokens == 120)
                assert(math.type(ctx.request.measurement.max_input_bytes) == "integer")
                assert(ctx.request.measurement.max_input_bytes == 4096)
                assert(ctx.request.messages == nil)
                assert(ctx.request.instructions == nil)
                assert(ctx.request.tools == nil)
                assert(ctx.request.content == nil)
                return { provider = "media", model = "vendor/media", operation = "image" }
            end"#,
        )
        .unwrap();
        let mut request = ModelRequest::default();
        let mut message = Message::user("secret prompt");
        message.content = Content::new([
            Part::Text {
                text: "secret prompt".to_owned(),
                citations: Vec::new(),
                transcript: None,
            },
            Part::Image {
                source: MediaSource::Url {
                    media_type: "image/png".to_owned(),
                    url: "https://example.com/secret.png".to_owned(),
                },
            },
        ]);
        request.messages = vec![message, Message::user("another secret")].into();
        request.output = Some(PartKind::Image);
        request.max_output_tokens = Some(64);
        request.measurement.input_tokens = Some(120);
        request.measurement.max_input_bytes = Some(4096);
        request.options.insert(TestOption);
        let candidates = vec![media_candidate()];

        let decision = policy
            .choose(&RouteContext {
                model_hint: "anything",
                candidates: &candidates,
                operation: None,
                request: RoutingRequest::Generate(&request),
                classification: None,
            })
            .unwrap()
            .unwrap();
        assert_eq!(decision.operation, Operation::Image);
    }

    #[test]
    fn the_lua_request_summary_names_embedding_and_decision_requests() {
        let candidates = vec![media_candidate()];
        let embed_policy = LuaPolicy::new(
            r#"function route(ctx)
                assert(ctx.request.kind == "embed")
                assert(ctx.request.output == nil)
                assert(#ctx.request.inputs == 1)
                assert(ctx.request.inputs[1] == "text")
                assert(#ctx.request.options == 0)
                assert(ctx.request.max_output_tokens == nil)
                assert(ctx.request.measurement.input_tokens == 7)
                assert(ctx.request.measurement.max_input_bytes == nil)
                return { provider = "media", model = "vendor/media", operation = "embed" }
            end"#,
        )
        .unwrap();
        let embed = EmbedRequest {
            input: vec![Content::text("a document")],
            measurement: RequestMeasurement {
                input_tokens: Some(7),
                ..RequestMeasurement::default()
            },
            ..EmbedRequest::default()
        };
        let decision = embed_policy
            .choose(&RouteContext {
                model_hint: "anything",
                candidates: &candidates,
                operation: Some(Operation::Embed),
                request: RoutingRequest::Embed(&embed),
                classification: None,
            })
            .unwrap()
            .unwrap();
        assert_eq!(decision.operation, Operation::Embed);

        let decide_policy = LuaPolicy::new(
            r#"function route(ctx)
                assert(ctx.request.kind == "decide")
                assert(ctx.request.output == nil)
                assert(#ctx.request.inputs == 1)
                assert(ctx.request.inputs[1] == "text")
                assert(#ctx.request.options == 0)
                assert(ctx.request.max_output_tokens == nil)
                assert(ctx.request.measurement.input_tokens == nil)
                assert(ctx.request.measurement.max_input_bytes == nil)
                return { provider = "media", model = "vendor/media", operation = "decide" }
            end"#,
        )
        .unwrap();
        let decide = DecisionRequest {
            input: Content::text("a question"),
            ..DecisionRequest::default()
        };
        let decision = decide_policy
            .choose(&RouteContext {
                model_hint: "anything",
                candidates: &candidates,
                operation: Some(Operation::Decide),
                request: RoutingRequest::Decide(&decide),
                classification: None,
            })
            .unwrap()
            .unwrap();
        assert_eq!(decision.operation, Operation::Decide);
    }

    #[test]
    fn the_request_summary_preserves_large_u64_measurements_exactly() {
        let candidates = vec![media_candidate()];
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                assert(type(ctx.request.measurement.input_tokens) == "string")
                assert(ctx.request.measurement.input_tokens == "18446744073709551615")
                assert(type(ctx.request.measurement.max_input_bytes) == "string")
                assert(ctx.request.measurement.max_input_bytes == "9223372036854775808")
                return { provider = "media", model = "vendor/media", operation = "chat" }
            end"#,
        )
        .unwrap();
        let mut request = ModelRequest::default();
        request.measurement.input_tokens = Some(u64::MAX);
        request.measurement.max_input_bytes = Some(9_223_372_036_854_775_808);
        policy
            .choose(&RouteContext {
                model_hint: "anything",
                candidates: &candidates,
                operation: None,
                request: RoutingRequest::Generate(&request),
                classification: None,
            })
            .unwrap()
            .unwrap();

        let boundary = LuaPolicy::new(
            r#"function route(ctx)
                assert(math.type(ctx.request.measurement.input_tokens) == "integer")
                assert(ctx.request.measurement.input_tokens == 9223372036854775807)
                assert(type(ctx.request.measurement.max_input_bytes) == "string")
                assert(ctx.request.measurement.max_input_bytes == "9223372036854775808")
                assert(math.type(ctx.request.max_output_tokens) == "integer")
                assert(ctx.request.max_output_tokens == 4294967295)
                return { provider = "media", model = "vendor/media", operation = "chat" }
            end"#,
        )
        .unwrap();
        let request = ModelRequest {
            max_output_tokens: Some(u32::MAX),
            measurement: RequestMeasurement {
                input_tokens: Some(9_223_372_036_854_775_807),
                max_input_bytes: Some(9_223_372_036_854_775_808),
            },
            ..ModelRequest::default()
        };
        boundary
            .choose(&RouteContext {
                model_hint: "anything",
                candidates: &candidates,
                operation: None,
                request: RoutingRequest::Generate(&request),
                classification: None,
            })
            .unwrap()
            .unwrap();
    }

    #[test]
    fn classification_converts_null_bool_negative_and_large_numbers() {
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                assert(ctx.classification.null == nil)
                assert(ctx.classification.boolean == true)
                assert(ctx.classification.negative == -7)
                assert(ctx.classification.integer == 3)
                assert(ctx.classification.large > 1e18)
                assert(ctx.classification.float == 1.5)
                assert(ctx.classification.array[1] == "a")
                assert(ctx.classification.array[2] == nil)
                assert(ctx.classification.array[3] == "c")
                return {
                    provider = "cheap",
                    model = "vendor/small",
                    operation = "chat",
                }
            end"#,
        )
        .unwrap();
        let classification = RoutingClassification::new(serde_json::json!({
            "null": null,
            "boolean": true,
            "negative": -7,
            "integer": 3,
            "large": 18446744073709551615_u64,
            "float": 1.5,
            "array": ["a", null, "c"],
        }));
        let candidates = candidates();
        assert_eq!(
            policy
                .choose(&RouteContext {
                    model_hint: "x",
                    operation: None,
                    request: RoutingRequest::Generate(&ModelRequest::default()),
                    candidates: &candidates,
                    classification: Some(&classification),
                })
                .unwrap()
                .unwrap()
                .provider,
            "cheap"
        );
    }

    #[test]
    fn a_classification_nested_past_the_depth_limit_is_unusable() {
        let policy = LuaPolicy::new("function route(ctx) return nil end").unwrap();
        let mut value = serde_json::json!(0);
        for _ in 0..=MAX_JSON_DEPTH {
            value = serde_json::Value::Array(vec![value]);
        }
        let classification = RoutingClassification::new(value);
        let candidates = candidates();
        let error = policy
            .choose(&RouteContext {
                model_hint: "x",
                operation: None,
                request: RoutingRequest::Generate(&ModelRequest::default()),
                candidates: &candidates,
                classification: Some(&classification),
            })
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("classification"), "{error:?}");
    }

    #[test]
    fn a_classification_at_the_depth_limit_is_accepted() {
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                local nested = ctx.classification
                for _ = 1, 32 do
                    assert(type(nested) == "table")
                    nested = nested[1]
                end
                return nil
            end"#,
        )
        .unwrap();
        let mut value = serde_json::json!(0);
        for _ in 0..32 {
            value = serde_json::Value::Array(vec![value]);
        }
        let classification = RoutingClassification::new(value);
        let candidates = candidates();
        assert!(
            policy
                .choose(&RouteContext {
                    model_hint: "x",
                    operation: Some(Operation::Embed),
                    request: RoutingRequest::Generate(&ModelRequest::default()),
                    candidates: &candidates,
                    classification: Some(&classification),
                })
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_runaway_script_fails_closed_at_the_instruction_limit() {
        let error = choose("function route(ctx) while true do end end").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal);
        assert!(error.message.contains("instruction limit"), "{error:?}");
    }

    #[test]
    fn a_pcall_loop_fails_closed_without_hanging_the_caller() {
        // A protected call around a runaway loop was how the hook's error could be caught and the
        // script kept alive forever. `pcall` is absent, so the call fails at once; the worker plus
        // timeout keeps a regression from parking the test thread.
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                while true do
                    pcall(function() while true do end end)
                end
            end"#,
        )
        .unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let candidates = candidates();
            let outcome = policy.choose(&RouteContext {
                model_hint: "x",
                operation: None,
                request: RoutingRequest::Generate(&ModelRequest::default()),
                candidates: &candidates,
                classification: None,
            });
            let _ = sender.send(outcome.map(|decision| decision.map(|made| made.provider)));
        });
        let outcome = match receiver.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(outcome) => outcome,
            Err(_) => panic!("a pcall loop must not hang past the instruction budget"),
        };
        let error = outcome.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal, "{error:?}");
        assert!(
            error.message.contains("pcall") || error.message.contains("instruction limit"),
            "{error:?}"
        );
    }

    #[test]
    fn an_exhausted_policy_refuses_every_later_call() {
        let policy = LuaPolicy::with_limits(
            r#"function route(ctx)
                if ctx.hint == "runaway" then
                    while true do end
                end
                return { provider = "cheap", model = "vendor/small", operation = "chat" }
            end"#,
            LuaLimits::new(1024 * 1024, 2_000).unwrap(),
        )
        .unwrap();
        let candidates = candidates();
        let runaway = policy
            .choose(&RouteContext {
                model_hint: "runaway",
                operation: None,
                request: RoutingRequest::Generate(&ModelRequest::default()),
                candidates: &candidates,
                classification: None,
            })
            .unwrap_err();
        assert_eq!(runaway.kind, ErrorKind::Internal, "{runaway:?}");
        assert!(runaway.message.contains("instruction limit"), "{runaway:?}");

        let later = policy
            .choose(&RouteContext {
                model_hint: "ordinary",
                operation: None,
                request: RoutingRequest::Generate(&ModelRequest::default()),
                candidates: &candidates,
                classification: None,
            })
            .unwrap_err();
        assert_eq!(later.kind, ErrorKind::Internal, "{later:?}");
        assert!(
            later.message.contains("instruction limit"),
            "an exhausted VM must stay exhausted rather than run another call: {later:?}"
        );
    }

    #[test]
    fn an_allocation_beyond_the_memory_limit_fails_closed() {
        let error = choose(
            "function route(ctx) local x = string.rep('x', 64 * 1024 * 1024) return nil end",
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal);
    }

    #[test]
    fn the_pure_standard_libraries_work_and_dangerous_ones_are_absent() {
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                assert(os == nil, "os must be absent")
                assert(io == nil, "io must be absent")
                assert(package == nil, "package must be absent")
                assert(debug == nil, "debug must be absent")
                assert(dofile == nil, "dofile must be absent")
                assert(loadfile == nil, "loadfile must be absent")
                assert(load == nil, "load must be absent")
                assert(loadstring == nil, "loadstring must be absent")
                assert(require == nil, "require must be absent")
                assert(print == nil, "print must be absent")
                assert(warn == nil, "warn must be absent")
                assert(collectgarbage == nil, "collectgarbage must be absent")
                assert(pcall == nil, "pcall must be absent")
                assert(xpcall == nil, "xpcall must be absent")
                assert(string.find == nil, "string.find must be absent")
                assert(string.match == nil, "string.match must be absent")
                assert(string.gmatch == nil, "string.gmatch must be absent")
                assert(string.gsub == nil, "string.gsub must be absent")
                assert(type(string.upper) == "function")
                assert(("abc"):upper() == "ABC")
                assert(type(table.concat) == "function")
                assert(type(math.random) == "function")
                assert(type(utf8.len) == "function")
                assert(type(pairs) == "function")
                assert(type(ipairs) == "function")
                return { provider = "cheap", model = "vendor/small", operation = "chat" }
            end"#,
        )
        .unwrap();
        let candidates = candidates();
        let decision = policy
            .choose(&RouteContext {
                model_hint: "x",
                candidates: &candidates,
                operation: None,
                request: RoutingRequest::Generate(&ModelRequest::default()),
                classification: None,
            })
            .unwrap()
            .unwrap();
        assert_eq!(decision.provider, "cheap");

        // Reaching for a denied global fails rather than finding a filesystem or shell entry point.
        let error = choose(
            r#"function route(ctx)
                return os.execute("echo should-not-run")
            end"#,
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal);

        // The native pattern functions are gone, so a pathological pattern cannot block the VM in C.
        for call in [
            "string.find('aaaa', 'a-a-a-a-b')",
            "string.match('aaaa', 'a-a-a-a-b')",
            "string.gmatch('aaaa', 'a-a-a-a-b')()",
            "string.gsub('aaaa', 'a-a-a-a-b', 'x')",
        ] {
            let script = format!("function route(ctx) return {call} end");
            let error = choose(&script).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Internal, "{call}: {error:?}");
        }
    }

    #[test]
    fn invalid_returns_are_refused_strictly() {
        let scripts = [
            ("return 'cheap'", "decision"),
            ("return 42", "decision"),
            ("return true", "decision"),
            ("return { provider = 'cheap' }", "model"),
            ("return { model = 'vendor/small' }", "provider"),
            (
                "return { provider = 1, model = 'vendor/small' }",
                "provider",
            ),
            (
                "return { provider = 'cheap', model = 'vendor/small', extra = true }",
                "decision",
            ),
            (
                "return { provider = '', model = 'vendor/small' }",
                "provider",
            ),
            (
                "return { provider = 'cheap', model = 'not-a-ref' }",
                "model",
            ),
            (
                "return nil, { provider = 'cheap', model = 'vendor/small' }",
                "decision",
            ),
            (
                "return { [1] = 'x', provider = 'cheap', model = 'vendor/small' }",
                "decision",
            ),
            (
                "return { provider = 'cheap', model = 'vendor/small' }",
                "operation",
            ),
            (
                "return { provider = 'cheap', model = 'vendor/small', operation = 'fly' }",
                "operation",
            ),
            (
                "return { provider = 'cheap', model = 'vendor/small', operation = 1 }",
                "operation",
            ),
            (
                "return { provider = 'missing', model = 'vendor/small', operation = 'chat' }",
                "provider",
            ),
            (
                "return { provider = 'cheap', model = 'vendor/missing', operation = 'chat' }",
                "model",
            ),
            (
                "return { provider = 'strong', model = 'vendor/small', operation = 'chat' }",
                "model",
            ),
        ];
        for (body, field) in scripts {
            let error = choose(&format!("function route(ctx) {body} end")).unwrap_err();
            assert_eq!(
                error.field.as_deref(),
                Some(field),
                "body {body:?} gave {error:?}"
            );
            assert!(
                matches!(
                    error.kind,
                    ErrorKind::Unusable | ErrorKind::NotFound | ErrorKind::UnknownModel
                ),
                "body {body:?} gave {error:?}"
            );
        }
    }

    #[test]
    fn syntax_load_and_runtime_errors_fail_closed() {
        let error = LuaPolicy::new("function route(ctx) this is not lua end").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("script"));

        let error = LuaPolicy::new("local x = 1").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("script"));

        let error = LuaPolicy::new("route = 5").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("script"));

        let error = choose("function route(ctx) error('boom') end").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal);
        assert!(error.message.contains("boom"), "{error:?}");

        let error = choose("function route(ctx) return missing.field end").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal);
    }

    #[test]
    fn configured_limits_apply_and_zero_limits_are_refused() {
        let policy = LuaPolicy::with_limits(
            "function route(ctx) return nil end",
            LuaLimits::new(4 * 1024 * 1024, 5_000).unwrap(),
        )
        .unwrap();
        let candidates = candidates();
        assert!(
            policy
                .choose(&RouteContext {
                    model_hint: "x",
                    operation: Some(Operation::Embed),
                    request: RoutingRequest::Generate(&ModelRequest::default()),
                    candidates: &candidates,
                    classification: None,
                })
                .unwrap()
                .is_none()
        );

        for limits in [
            LuaLimits {
                memory_bytes: 0,
                instructions: 1_000,
            },
            LuaLimits {
                memory_bytes: 1_024,
                instructions: 0,
            },
        ] {
            let error =
                LuaPolicy::with_limits("function route(ctx) return nil end", limits).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid);
            assert_eq!(error.field.as_deref(), Some("limits"));
        }

        let tight = LuaPolicy::with_limits(
            "function route(ctx) while true do end end",
            LuaLimits::new(1024 * 1024, 2_000).unwrap(),
        )
        .unwrap();
        let error = tight
            .choose(&RouteContext {
                model_hint: "x",
                operation: None,
                request: RoutingRequest::Generate(&ModelRequest::default()),
                candidates: &candidates,
                classification: None,
            })
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal);
        assert!(error.message.contains("instruction limit"), "{error:?}");
    }

    #[test]
    fn the_lua_policy_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LuaPolicy>();
    }
}
