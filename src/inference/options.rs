//! Options one driver understands, kept typed until the moment they are erased.
//!
//! # The problem this exists for
//!
//! A request has to be one type, so that a `Generator` can be a trait object; but a provider's
//! options are not one type, and two of them differ per operation. The same vendor offers
//! `image { size, quality }` and `text { temperature, top_p }`, and a single struct holding both would
//! carry `size` on a text call.
//!
//! So the options are **typed at both ends and erased only in between**: whoever builds the call
//! inserts a concrete value, whoever serves it asks for that concrete type back. A misspelled name is
//! not a value that fails at runtime; it is not code that compiles.
//!
//! One contract is not enforceable by the compiler: two types in the process must not declare the same
//! [`ProviderOptions::ID`]. If they did, [`accept`] would pass on the shared name and the driver's
//! `get::<T>()` would find a value of the other type and return `None` — a setting silently ignored,
//! which is the state this module exists to prevent. Ids are written as literals in the driver's own
//! crate, so the collision is visible in a review.
//!
//! # What this costs
//!
//! A request carrying `Options` cannot derive `Serialize`: a `Box<dyn Any>` has no wire form. That is
//! the honest price. An application that must persist a request chooses its own representation,
//! instead of the whole request being modelled around a value the crate never reads.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// One driver's options for one of its operations.
///
/// Implemented next to the operation it configures — in a driver, in `inference/driver/`. The id is a literal, so
/// it cannot be assembled from user input by mistake, and it is unique in the process.
pub trait ProviderOptions: Send + Sync + 'static {
    /// A stable name, `vendor/operation`, such as `openai/text` or `openai/image`.
    ///
    /// It appears in error messages and in the list a driver declares it accepts, which is what turns
    /// "this driver ignored your settings" into "this driver does not know that name".
    const ID: &'static str;

    /// Whether this option set asks the provider to run its own hosted web search.
    ///
    /// Defaults to `false`. The router evaluates this on the options projected to each candidate's
    /// provider, so one provider's hosted-search option does not constrain another candidate; it
    /// never infers an operation from options.
    fn requires_hosted_web_search(&self) -> bool {
        false
    }
}

/// A value behind the erasure, with the one thing a caller needs from it: a downcast.
///
/// `Box<dyn Any>` would do, but the values live in an `Arc` so that cloning a request is a map of
/// reference-count bumps rather than a deep copy of every driver's settings.
trait Erased: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn requires_hosted_web_search(&self) -> bool;
}

impl<T: ProviderOptions> Erased for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn requires_hosted_web_search(&self) -> bool {
        ProviderOptions::requires_hosted_web_search(self)
    }
}

/// The typed options of one call, keyed by name.
///
/// One value per name, because two values for one operation have no meaning: a driver asks for the
/// type it serves, and either finds it or does not.
#[derive(Default, Clone)]
pub struct Options(BTreeMap<&'static str, Arc<dyn Erased>>);

impl Options {
    /// Empty.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one driver's options, replacing whatever was under the same name.
    ///
    /// Nothing is validated beyond the type system: `T::ID` is a literal in the driver's crate, so
    /// there is no syntax to get wrong.
    pub fn insert<T: ProviderOptions>(&mut self, value: T) -> &mut Self {
        self.0.insert(T::ID, Arc::new(value));
        self
    }

    /// The options of one type, when this call carries them.
    #[must_use]
    pub fn get<T: ProviderOptions>(&self) -> Option<&T> {
        self.0
            .get(T::ID)
            .and_then(|value| value.as_any().downcast_ref())
    }

    /// Whether anything is carried under this name.
    #[must_use]
    pub fn contains(&self, id: &str) -> bool {
        self.0.contains_key(id)
    }

    /// Whether any carried option asks the provider to run its own hosted web search.
    ///
    /// Any-set semantics: one entry returning `true` is enough. The router calls this on each
    /// candidate's projected option set to know whether that candidate must declare
    /// [`Capabilities::hosted_web_search`](crate::inference::Capabilities::hosted_web_search), never
    /// to infer an operation.
    #[must_use]
    pub fn requires_hosted_web_search(&self) -> bool {
        self.0
            .values()
            .any(|value| value.requires_hosted_web_search())
    }

    /// Every name in the set, in a stable order.
    pub fn ids(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.0.keys().copied()
    }

    /// A copy holding only the entries whose name is in `accepted`.
    ///
    /// Each kept entry is the same value shared with the original, and the original is left
    /// unchanged. An empty list keeps nothing: a provider that accepts no options receives an empty
    /// set rather than another candidate's options.
    #[must_use]
    pub fn retain_accepted(&self, accepted: &[&str]) -> Self {
        let mut retained = BTreeMap::new();
        for (id, value) in &self.0 {
            if accepted.contains(id) {
                retained.insert(*id, Arc::clone(value));
            }
        }
        Self(retained)
    }

    /// Whether there is nothing here.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// How many entries there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

impl std::fmt::Debug for Options {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The values are `dyn Any`: printing them would need a bound this type deliberately does not
        // have, and printing nothing but names is what a reader of a request actually needs.
        formatter
            .debug_struct("Options")
            .field("ids", &self.0.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Refuse options a driver does not recognise.
///
/// Called before dispatch rather than inside it: a driver that silently ignored an unknown name would
/// be the state this module exists to prevent, and a driver that checked on its own would duplicate
/// the same five lines.
///
/// # Errors
///
/// The set carries a name this driver does not accept. The error names the option, so the caller can
/// see which of several was wrong.
pub fn accept(options: &Options, accepts: &[&str]) -> Result<()> {
    for id in options.ids() {
        if !accepts.contains(&id) {
            return Err(
                Error::invalid(format!("this driver does not understand the option {id}"))
                    .at(format!("options.{id}")),
            );
        }
    }
    Ok(())
}

/// Which knob a report is about.
///
/// One vocabulary for warnings and errors, so "the output was adjusted" and "the tools were dropped"
/// point at the same coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "about", rename_all = "snake_case")]
pub enum Field {
    /// The model reference.
    Model,
    /// The conversation sent.
    Messages,
    /// The per-call instructions.
    Instructions,
    /// What to produce.
    Output,
    /// The tool set offered.
    Tools,
    /// The output token ceiling.
    MaxOutputTokens,
    /// One driver's options.
    Extension {
        /// Which one, as [`ProviderOptions::ID`].
        id: String,
    },
}

/// A requested field the driver could not honour **in full**.
///
/// Informational: the response is still usable. A field that could not be honoured *at all* is an
/// error, not a warning, because otherwise "degraded" becomes a bucket that hides refusals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Warning {
    /// Which knob was adjusted.
    pub field: Field,
    /// A stable machine label, such as `"quantized"` or `"not_supported"`.
    pub code: String,
    /// The explanation a human reads.
    pub message: String,
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;

    #[derive(Debug, PartialEq)]
    struct Text {
        temperature: f32,
    }

    impl ProviderOptions for Text {
        const ID: &'static str = "test/text";
    }

    #[derive(Debug, PartialEq)]
    struct Image {
        size: u32,
    }

    impl ProviderOptions for Image {
        const ID: &'static str = "test/image";
    }

    #[derive(Debug)]
    struct HostedSearch;

    impl ProviderOptions for HostedSearch {
        const ID: &'static str = "test/hosted-search";

        fn requires_hosted_web_search(&self) -> bool {
            true
        }
    }

    #[test]
    fn one_type_is_found_by_its_own_type() {
        let mut options = Options::new();
        options.insert(Text { temperature: 0.2 });

        assert_eq!(options.get::<Text>(), Some(&Text { temperature: 0.2 }));
        assert!(
            options.get::<Image>().is_none(),
            "a text call carries no image options"
        );
    }

    #[test]
    fn two_operations_of_one_driver_keep_separate_options() {
        // The case a single struct per vendor would get wrong: `size` on a text call.
        let mut options = Options::new();
        options.insert(Text { temperature: 0.0 });
        options.insert(Image { size: 1024 });
        assert_eq!(
            options.ids().collect::<Vec<_>>(),
            vec!["test/image", "test/text"]
        );
        assert_eq!(options.len(), 2);
    }

    #[test]
    fn inserting_the_same_name_twice_replaces_it() {
        let mut options = Options::new();
        options.insert(Text { temperature: 0.9 });
        options.insert(Text { temperature: 0.1 });
        assert_eq!(options.len(), 1);
        assert_eq!(options.get::<Text>().unwrap().temperature, 0.1);
    }

    #[test]
    fn a_driver_refuses_a_name_it_does_not_accept() {
        let mut options = Options::new();
        options.insert(Text { temperature: 0.2 });
        accept(&options, &["test/text"]).unwrap();

        options.insert(Image { size: 512 });
        let error = accept(&options, &["test/text"]).unwrap_err();
        assert_eq!(error.kind, crate::ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("options.test/image"));
    }

    #[test]
    fn an_empty_set_is_accepted_by_any_driver() {
        accept(&Options::new(), &[]).unwrap();
    }

    #[test]
    fn options_survive_a_clone_because_a_request_is_cloned_for_a_retry() {
        let mut options = Options::new();
        options.insert(Text { temperature: 0.3 });
        let copy = options.clone();
        assert_eq!(copy.get::<Text>(), Some(&Text { temperature: 0.3 }));
    }

    #[test]
    fn projecting_options_keeps_only_the_accepted_entries() {
        let mut options = Options::new();
        options.insert(Text { temperature: 0.2 });
        options.insert(Image { size: 1024 });

        let projected = options.retain_accepted(&["test/text"]);
        assert_eq!(projected.ids().collect::<Vec<_>>(), vec!["test/text"]);
        assert_eq!(projected.get::<Text>(), Some(&Text { temperature: 0.2 }));
        assert!(projected.get::<Image>().is_none());
        assert_eq!(
            projected.clone().get::<Text>(),
            projected.get::<Text>(),
            "a projected set clones with the same entries"
        );

        assert_eq!(options.len(), 2, "the original options are left unchanged");
        assert!(options.get::<Image>().is_some());
    }

    #[test]
    fn projecting_options_shares_entries_and_keeps_the_map_order() {
        let mut options = Options::new();
        options.insert(Text { temperature: 0.2 });
        options.insert(Image { size: 1024 });

        let projected = options.retain_accepted(&["test/text", "test/image", "test/unknown"]);
        assert_eq!(
            projected.ids().collect::<Vec<_>>(),
            vec!["test/image", "test/text"],
            "kept names stay in the map's order and an unknown accepted name adds nothing"
        );
        let original = options.0.get("test/text").unwrap();
        let kept = projected.0.get("test/text").unwrap();
        assert!(
            Arc::ptr_eq(original, kept),
            "a kept entry is shared with the original rather than copied"
        );
    }

    #[test]
    fn projecting_with_an_empty_accept_list_or_an_empty_set_is_empty() {
        let mut options = Options::new();
        options.insert(Text { temperature: 0.2 });

        let empty = options.retain_accepted(&[]);
        assert!(empty.is_empty());
        assert!(empty.ids().next().is_none());

        let also_empty = Options::new().retain_accepted(&["test/text"]);
        assert!(also_empty.is_empty());
    }

    #[test]
    fn hosted_web_search_is_an_any_set_property() {
        assert!(!Options::new().requires_hosted_web_search());

        let mut options = Options::new();
        options.insert(Text { temperature: 0.2 });
        assert!(!options.requires_hosted_web_search());

        options.insert(HostedSearch);
        assert!(options.requires_hosted_web_search());

        let projected = options.retain_accepted(&["test/text"]);
        assert!(
            !projected.requires_hosted_web_search(),
            "projection keeps only the entries whose names were accepted"
        );
    }

    #[test]
    fn the_debug_form_names_the_options_without_printing_values() {
        let mut options = Options::new();
        options.insert(Text { temperature: 0.2 });
        let text = format!("{options:?}");
        assert!(text.contains("test/text"), "{text}");
        assert!(!text.contains("0.2"), "{text}");
    }
}
