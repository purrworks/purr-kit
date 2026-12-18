//! The telemetry layer: two macros, and the rules that decide what may be emitted.
//!
//! With the `tracing` feature on, [`event!`](event) and [`span!`](span) forward to the `tracing`
//! crate; with it off, they emit no event, hand back a disabled span and evaluate none of their field
//! expressions, so a build that did not ask for telemetry carries no events, no subscriber, no clock
//! read from a field and no `tracing` in its dependency graph. Everything else in this file is the
//! small amount of bookkeeping that makes that switch invisible at the call site — a mark for a
//! duration, and the value a disabled span hands back.
//!
//! Three rules decide what may be emitted, and they are the reason this is a module rather than a
//! dependency a caller installs:
//!
//! 1. **A fact a return value can carry is returned, not logged.** [`crate::tool::Refresh`] reports
//!    what a refresh changed; an event repeating it would be a second copy of a returned value, and a
//!    log that repeats what the caller already holds is one nobody reads. An event exists for what no
//!    return value has: how long something took, how many bytes crossed a wire, which route an option
//!    set selected, and the work that succeeded invisibly — a reconnection, a trimmed log.
//! 2. **Nothing private is a field.** No request or response header, no body, no tool argument, no
//!    `EnvPolicy::inject` value, no `SessionSpec::argv`. A field is one of this crate's own value
//!    types, an enum, a number, a boolean, a duration or a byte count, and a secret cannot be spelled
//!    as one of those.
//! 3. **`error!` does not exist here.** A failure a caller must handle is an `Err`, and a failure
//!    logged instead is one nobody acts on. `tests/no_error_level.rs` fails if the word appears in
//!    `src/`.
//!
//! `info_span!` values are created where the work starts rather than by `#[instrument]`: the
//! attribute macro needs `tracing-attributes` and a procedural macro in every build, and a span written
//! by hand can carry a field the driver already computed.

/// A span, when the `tracing` feature is on.
///
/// The crate is named `tracing` too, so every path here is absolute: `::tracing` is the dependency,
/// and a bare `tracing::` would name the module this macro is written in.
#[cfg(feature = "tracing")]
macro_rules! span {
    ($name:expr, $($fields:tt)*) => {
        ::tracing::info_span!($name, $($fields)*)
    };
}

/// One event, at the level it names, when the `tracing` feature is on.
///
/// The level is a bare word rather than a path so that the call site reads as prose; the six arms are
/// three levels with and without a parent, which is every shape this crate uses. `parent:` comes before
/// the level because that is the order `tracing` takes them in.
#[cfg(feature = "tracing")]
macro_rules! event {
    (debug, parent: $parent:expr, $($tokens:tt)*) => {
        ::tracing::event!(parent: $parent, ::tracing::Level::DEBUG, $($tokens)*)
    };
    (info, parent: $parent:expr, $($tokens:tt)*) => {
        ::tracing::event!(parent: $parent, ::tracing::Level::INFO, $($tokens)*)
    };
    (warn, parent: $parent:expr, $($tokens:tt)*) => {
        ::tracing::event!(parent: $parent, ::tracing::Level::WARN, $($tokens)*)
    };
    (debug, $($tokens:tt)*) => {
        ::tracing::event!(::tracing::Level::DEBUG, $($tokens)*)
    };
    (info, $($tokens:tt)*) => {
        ::tracing::event!(::tracing::Level::INFO, $($tokens)*)
    };
    (warn, $($tokens:tt)*) => {
        ::tracing::event!(::tracing::Level::WARN, $($tokens)*)
    };
}

/// A span, when the `tracing` feature is off: no span, nothing recorded and no field evaluated.
///
/// Every expression is type-checked inside a closure that is never invoked, so a call site keeps one
/// shape in both builds and a field is still checked against the types it has with `tracing` on, but
/// the expression never runs: no formatting, no clock read, no side effect. A field that referenced a
/// local still counts as a use, so a build without telemetry does not grow unused-variable warnings.
/// Fields are written `name = value` in both builds for that reason: the shorthand form is a local's
/// name, and a name is not something this arm can hold without the value beside it.
#[cfg(not(feature = "tracing"))]
macro_rules! span {
    ($name:expr, $($field:ident = $value:expr),* $(,)?) => {{
        let _ = || {
            let _ = &$name;
            $(let _ = &$value;)*
        };
        $crate::tracing::Disabled
    }};
}

/// One event, when the `tracing` feature is off: nothing recorded, no expression evaluated and no
/// clock read.
///
/// The parent, the field expressions and the name are type-checked in an uninvoked closure for the
/// reason the disabled [`span!`](span) gives, and `parent:` is accepted and discarded because an
/// event inside a span names it in both builds. The name comes last, and is a literal, because that
/// is where `tracing` takes it: one first would be read as a `format!` template, and a literal is
/// what tells this arm where the fields end.
#[cfg(not(feature = "tracing"))]
macro_rules! event {
    ($level:ident, parent: $parent:expr, $($field:ident = $value:expr,)* $name:literal) => {{
        let _ = || {
            let _ = &$parent;
            $(let _ = &$value;)*
            let _ = &$name;
        };
    }};
    ($level:ident, $($field:ident = $value:expr,)* $name:literal) => {{
        let _ = || {
            $(let _ = &$value;)*
            let _ = &$name;
        };
    }};
}

/// A value an event records through its `Debug` form, in either build.
///
/// `tracing` takes such a value as `field::debug(x)`; this names the same thing without a path a build
/// with the feature off cannot resolve. With the feature off it is the identity, which gives the
/// uninvoked type-check closure the same result type; it is never called at runtime in that build.
#[cfg(feature = "tracing")]
pub(crate) fn debug<T: std::fmt::Debug>(value: T) -> ::tracing::field::DebugValue<T> {
    ::tracing::field::debug(value)
}

/// A value an event records through its `Debug` form, in either build; the identity with the feature
/// off, where the type-check closure never calls it.
#[cfg(not(feature = "tracing"))]
pub(crate) fn debug<T>(value: T) -> T {
    value
}

/// A value an event records through its `Display` form, in either build.
#[cfg(feature = "tracing")]
pub(crate) fn display<T: std::fmt::Display>(value: T) -> ::tracing::field::DisplayValue<T> {
    ::tracing::field::display(value)
}

/// A value an event records through its `Display` form, in either build; the identity with the feature
/// off, where the type-check closure never calls it.
#[cfg(not(feature = "tracing"))]
pub(crate) fn display<T>(value: T) -> T {
    value
}

pub(crate) use {event, span};

/// What a span is when the feature is off, so a call site can hold one either way.
///
/// A unit struct rather than `()`, so that `let _session = span!(…)` is one value in both builds and a
/// call site does not have to name a type at all.
#[cfg(not(feature = "tracing"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Disabled;

/// A span value, whatever the feature set.
#[cfg(feature = "tracing")]
pub(crate) type Span = ::tracing::Span;

/// A span value, whatever the feature set.
#[cfg(not(feature = "tracing"))]
pub(crate) type Span = Disabled;

/// A start mark, so an event can report how long the work it names took.
///
/// A duration is the fact no return value carries, and it is only worth taking when something is
/// listening: with the feature off this is a unit struct and `now()` is a constant.
#[cfg(feature = "tracing")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Marked(std::time::Instant);

#[cfg(feature = "tracing")]
impl Marked {
    /// Take a mark.
    pub(crate) fn now() -> Self {
        Self(std::time::Instant::now())
    }

    /// Whole milliseconds since the mark, saturating rather than wrapping.
    pub(crate) fn millis(self) -> u64 {
        u64::try_from(self.0.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// A start mark, when the feature is off: there is no clock to read and no event to report.
#[cfg(not(feature = "tracing"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Marked;

#[cfg(not(feature = "tracing"))]
impl Marked {
    /// Take a mark, which is nothing.
    pub(crate) fn now() -> Self {
        Self
    }

    /// No time has passed, because no clock was read.
    pub(crate) fn millis(self) -> u64 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "tracing"))]
    #[test]
    fn disabled_macros_type_check_fields_without_evaluating_them() {
        fn must_not_run() -> u32 {
            panic!("a disabled telemetry field must not be evaluated")
        }
        let touched = std::cell::Cell::new(false);
        let touch = || {
            touched.set(true);
            7_u32
        };

        let disabled_span = span!("disabled.span", first = touch(), second = must_not_run(),);
        assert_eq!(
            std::mem::size_of_val(&disabled_span),
            0,
            "a span with the feature off is no value at all"
        );

        event!(
            warn,
            parent: must_not_run(),
            first = touch(),
            second = must_not_run(),
            "disabled.event"
        );
        event!(info, field = touch(), "disabled.event");
        assert!(
            !touched.get(),
            "the field expressions must be type-checked without being called"
        );
    }

    #[test]
    fn a_mark_measures_time_only_when_a_subscriber_can_hear_it() {
        // The property that keeps the layer free in the core build: with the feature off nothing is
        // read, and with it on the number grows. A zero under the feature would mean the mark was
        // taken and never asked, which is the same bug as a field that is never recorded.
        let marked = Marked::now();
        #[cfg(feature = "tracing")]
        {
            std::thread::sleep(std::time::Duration::from_millis(2));
            assert!(marked.millis() >= 2, "{}", marked.millis());
        }
        #[cfg(not(feature = "tracing"))]
        assert_eq!(
            std::mem::size_of_val(&marked),
            0,
            "a mark with the feature off is no value at all"
        );
    }
}
