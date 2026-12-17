//! The Lua routing policy, behind `router-lua`.
//!
//! The script runs in a sandboxed Lua 5.4 state that loads only the pure standard libraries
//! (`string`, `table`, `math` and `utf8` plus the base functions) and removes the base library's
//! file and loader entry points. There is no `os`, `io`, `package`, `debug` or network surface, and
//! no Rust callback, credential or store crosses into Lua: the script sees one table of plain data
//! and returns `nil` or `{ provider = "...", model = "..." }`.
//!
//! Script errors, invalid returns and selections naming an unregistered provider or target are
//! errors, so a broken script fails the call closed rather than letting a weaker default answer it.

use mlua::chunk::ChunkMode;
use mlua::{Function, Lua, LuaOptions, MultiValue, StdLib, Table, Value};
use serde::Serialize;

use super::policy::{RouteContext, RoutingPolicy};
use super::route::{RouteCandidate, RouteDecision};
use crate::error::{Error, ErrorKind, Result};
use crate::inference::{Capabilities, ModelRef};

/// Globals removed from the VM even though the loaded library set does not install them, and the base
/// functions that reach files, load code, print or run the collector.
const DENIED_GLOBALS: [&str; 12] = [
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
];

/// A [`RoutingPolicy`] implemented by a Lua script defining `route(ctx)`.
///
/// The script is compiled and its top-level chunk runs once in [`LuaPolicy::new`], so a syntax error
/// or a missing `route` function is refused where the policy is built. Each call builds the context
/// table, invokes `route`, and validates the returned table strictly; no hot reload or watcher
/// exists, so changing the policy means building another one. The `send` feature makes the VM and its
/// function handles `Send + Sync`, with mlua serialising access inside the state, so no outer mutex is
/// needed for a `Router` to stay shareable.
pub struct LuaPolicy {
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
        let script = script.into();
        let lua = Lua::new_with(
            StdLib::STRING | StdLib::TABLE | StdLib::MATH | StdLib::UTF8,
            LuaOptions::default(),
        )
        .map_err(|error| {
            Error::invalid(format!("could not create the Lua routing state: {error}")).at("script")
        })?;

        let globals = lua.globals();
        for name in DENIED_GLOBALS {
            globals.set(name, Value::Nil).map_err(|error| {
                Error::invalid(format!("could not remove Lua global {name:?}: {error}"))
                    .at("script")
            })?;
        }

        lua.load(&script)
            .set_mode(ChunkMode::Text)
            .set_name("router-policy")
            .exec()
            .map_err(|error| {
                Error::invalid(format!("the Lua routing script failed to load: {error}"))
                    .at("script")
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

        Ok(Self { route, lua })
    }
}

impl std::fmt::Debug for LuaPolicy {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("LuaPolicy").finish_non_exhaustive()
    }
}

impl RoutingPolicy for LuaPolicy {
    fn choose(&self, context: &RouteContext<'_>) -> Result<Option<RouteDecision>> {
        let argument = context_table(&self.lua, context)?;
        let returned: MultiValue = self.route.call(argument).map_err(policy_failure)?;
        if returned.len() > 1 {
            return Err(Error::new(
                ErrorKind::Unusable,
                "a Lua routing script must return at most one value",
            )
            .at("decision"));
        }
        match returned.into_iter().next() {
            None | Some(Value::Nil) => Ok(None),
            Some(Value::Table(table)) => {
                let decision = decision_from_table(table)?;
                validate_against_candidates(&decision, context.candidates)?;
                Ok(Some(decision))
            }
            Some(other) => Err(Error::new(
                ErrorKind::Unusable,
                format!(
                    "a Lua routing script must return nil or a table with provider and model, got {}",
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

    if let Some(classification) = context.classification {
        let value = json_to_lua(lua, classification.value())?;
        table.set("classification", value).map_err(policy_failure)?;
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
        .set("inputs", wire_names(lua, &capabilities.inputs, "inputs")?)
        .map_err(policy_failure)?;
    table
        .set(
            "outputs",
            wire_names(lua, &capabilities.outputs, "outputs")?,
        )
        .map_err(policy_failure)?;
    table
        .set(
            "operations",
            wire_names(lua, &capabilities.operations, "operations")?,
        )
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

/// One sequence of serde snake_case names, using the same spelling the wire uses.
fn wire_names<T: Serialize>(lua: &Lua, values: &[T], field: &str) -> Result<Table> {
    let table = lua.create_table().map_err(policy_failure)?;
    for (index, value) in values.iter().enumerate() {
        let encoded = serde_json::to_value(value).map_err(|error| {
            Error::internal(format!(
                "could not encode a capability from {field} for Lua: {error}"
            ))
            .at("capabilities")
        })?;
        let serde_json::Value::String(name) = encoded else {
            return Err(Error::internal(format!(
                "a capability from {field} did not encode as a string"
            ))
            .at("capabilities"));
        };
        table.raw_set(index + 1, name).map_err(policy_failure)?;
    }
    Ok(table)
}

/// Convert a classification value into the Lua data its policy inspects.
fn json_to_lua(lua: &Lua, value: &serde_json::Value) -> Result<Value> {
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
                let converted = json_to_lua(lua, item)?;
                table
                    .raw_set(index + 1, converted)
                    .map_err(policy_failure)?;
            }
            Ok(Value::Table(table))
        }
        serde_json::Value::Object(map) => {
            let table = lua.create_table().map_err(policy_failure)?;
            for (key, item) in map {
                let converted = json_to_lua(lua, item)?;
                table
                    .raw_set(key.as_str(), converted)
                    .map_err(policy_failure)?;
            }
            Ok(Value::Table(table))
        }
    }
}

/// Read a script's returned table strictly: exactly `provider` and `model`, both non-empty strings.
fn decision_from_table(table: Table) -> Result<RouteDecision> {
    let mut provider: Option<String> = None;
    let mut model: Option<String> = None;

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
    Ok(RouteDecision { provider, model })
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
fn validate_against_candidates(
    decision: &RouteDecision,
    candidates: &[RouteCandidate],
) -> Result<()> {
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
    if !candidates.iter().any(|candidate| {
        candidate.provider == decision.provider && candidate.model == decision.model
    }) {
        return Err(Error::new(
            ErrorKind::UnknownModel,
            format!(
                "no route target for model {} on provider {:?} is registered",
                decision.model, decision.provider
            ),
        )
        .at("model"));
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
    use crate::inference::{Operation, Output};
    use crate::message::PartKind;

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
                    outputs: vec![Output::Text],
                    operations: vec![Operation::Chat, Operation::Embed],
                    embedding_dimensions: Some(768),
                    hosted_web_search: false,
                },
            },
            RouteCandidate {
                provider: "strong".to_owned(),
                model: ModelRef::new("vendor/large").unwrap(),
                name: "large".to_owned(),
                description: "a careful model for hard problems".to_owned(),
                score: 0.0,
                capabilities: Capabilities {
                    operations: vec![Operation::Chat],
                    hosted_web_search: true,
                    ..Capabilities::default()
                },
            },
        ]
    }

    fn choose(script: &str) -> Result<Option<RouteDecision>> {
        let policy = LuaPolicy::new(script)?;
        let candidates = candidates();
        policy.choose(&RouteContext {
            model_hint: "hard problem",
            candidates: &candidates,
            classification: None,
        })
    }

    #[test]
    fn a_valid_table_selects_provider_and_model_and_nil_returns_none() {
        let decision = choose(
            r#"function route(ctx)
                return { provider = "strong", model = "vendor/large" }
            end"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            decision,
            RouteDecision {
                provider: "strong".to_owned(),
                model: ModelRef::new("vendor/large").unwrap(),
            }
        );

        assert_eq!(
            choose("function route(ctx) return nil end").unwrap(),
            None,
            "nil asks the router for its default selection"
        );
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
                return nil
            end"#,
        )
        .unwrap();
        let candidates = candidates();
        let decision = policy
            .choose(&RouteContext {
                model_hint: "hard problem",
                candidates: &candidates,
                classification: None,
            })
            .unwrap();
        assert!(decision.is_none());
    }

    #[test]
    fn the_classification_table_is_visible_to_the_script() {
        let policy = LuaPolicy::new(
            r#"function route(ctx)
                assert(ctx.classification.intent == "code")
                assert(ctx.classification.confidence == 0.9)
                assert(ctx.classification.tags[1] == "rust")
                if ctx.classification.intent == "code" then
                    return { provider = "strong", model = "vendor/large" }
                end
                return { provider = "cheap", model = "vendor/small" }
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
                classification: Some(&classification),
            })
            .unwrap()
            .unwrap();
        assert_eq!(decision.provider, "strong");
        assert_eq!(decision.model.as_str(), "vendor/large");
    }

    #[test]
    fn a_script_can_weight_filter_and_randomise_with_its_own_logic() {
        // Filtering by capability and choosing with `math.random` is the script's own policy: the
        // crate ships no weight table or sampler for it.
        let policy = LuaPolicy::new(
            r#"function route(ctx)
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
                if #eligible == 0 then return nil end
                math.randomseed(7)
                local picked = eligible[math.random(#eligible)]
                local label = string.upper(picked.name)
                assert(label == "SMALL")
                return { provider = picked.provider, model = picked.model }
            end"#,
        )
        .unwrap();
        let candidates = candidates();
        let decision = policy
            .choose(&RouteContext {
                model_hint: "anything",
                candidates: &candidates,
                classification: None,
            })
            .unwrap()
            .unwrap();
        assert_eq!(decision.provider, "cheap");
        assert_eq!(decision.model.as_str(), "vendor/small");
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
                assert(type(string.find) == "function")
                assert(type(table.concat) == "function")
                assert(type(math.random) == "function")
                assert(type(utf8.len) == "function")
                assert(type(pairs) == "function")
                assert(type(ipairs) == "function")
                return { provider = "cheap", model = "vendor/small" }
            end"#,
        )
        .unwrap();
        let candidates = candidates();
        let decision = policy
            .choose(&RouteContext {
                model_hint: "x",
                candidates: &candidates,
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
                "return { provider = 'missing', model = 'vendor/small' }",
                "provider",
            ),
            (
                "return { provider = 'cheap', model = 'vendor/missing' }",
                "model",
            ),
            (
                "return { provider = 'strong', model = 'vendor/small' }",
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
    fn the_lua_policy_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LuaPolicy>();
    }
}
