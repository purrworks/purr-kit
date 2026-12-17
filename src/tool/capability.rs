//! What a tool may touch, and how it is handed the thing it asked for.
//!
//! A capability is **a name and a type**. The name is what a tool declares in
//! [`Tool::needs`](super::Tool::needs); the type is the one the application implemented [`Capability`]
//! for, and it is half of the declaration rather than something recovered at call time. Both halves
//! travel in one [`CapabilitySlot`], so a set can tell "nothing is provided under that name" from
//! "that name is provided by another type" and report each as what it is.
//!
//! The name is a `const` on a trait, so a capability purr-kit does not ship is added by implementing
//! [`Capability`] where the object is defined, and this crate is not changed. Nothing here is an enum,
//! which is what keeps that true.
//!
//! The set owns; the view borrows. [`CapSet`] holds one `Arc` per name, and a [`CapView`] hands out
//! references into that map, so nothing a tool receives can outlive the caller that assembled it.
//! That is the point of the borrow: an `Arc` placed in a tool's hand is a handle whose close nobody
//! can see, and a reference cannot be kept.
//!
//! One value per name, which is what makes the name a key. A second provider of a **different** type
//! under one name therefore replaces the first, as an insert must — and the set is then honest about
//! what it holds: every tool that declared the replaced type is refused as a mismatch, naming the type
//! that carries the name instead of claiming the capability is absent.

use std::any::{Any, TypeId, type_name};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::error::{Error, ErrorKind, Result};

/// One capability, named and typed: what a tool declares and what a set carries.
///
/// Built by [`CapabilitySlot::of`], which takes both halves from a single [`Capability`] impl, so a name
/// and the type that declared it cannot drift apart at a declaration site. It is a `const fn`, so a
/// slot lives in a `const` or a `static` and [`Tool::needs`](super::Tool::needs) can answer with a
/// borrowed slice, allocating nothing.
///
/// Identity is [`TypeId`]: a slot for one type never equals a slot for another, whatever the two
/// declare. `TypeId::of` is not a `const fn` before Rust 1.91, so a slot carries a function that
/// returns it rather than the value itself — the function is *called* when two slots are compared and
/// never evaluated in a constant, which is what lets this type be built in one on a compiler that
/// cannot. The representation is private for that reason: it can become the `TypeId` itself once the
/// promised toolchain allows it, and no caller changes.
///
/// Equality is therefore written out rather than derived. A derived `PartialEq` would compare the
/// function pointers, and identical code folding may give two distinct types one address — a false
/// match, which is the one answer this type exists to never give.
#[derive(Clone, Copy)]
pub struct CapabilitySlot {
    name: &'static str,
    identity: fn() -> TypeId,
    label: fn() -> &'static str,
}

impl CapabilitySlot {
    /// The slot of one capability: its name, and the type that carries it.
    #[must_use]
    pub const fn of<T: Capability + ?Sized>() -> Self {
        Self {
            name: T::NAME,
            identity: type_of::<T>,
            label: type_name_of::<T>,
        }
    }

    /// The name this capability is declared under.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }
}

impl PartialEq for CapabilitySlot {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && (self.identity)() == (other.identity)()
    }
}

impl Eq for CapabilitySlot {}

impl fmt::Debug for CapabilitySlot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The two functions, not the pointers: printing an address says nothing about which type a slot
        // is for, which is the only question a reader has.
        formatter
            .debug_struct("CapabilitySlot")
            .field("name", &self.name)
            .field("type", &(self.label)())
            .finish()
    }
}

/// The [`TypeId`] of a capability, reachable from a `const`.
///
/// A function rather than a `const`, because `TypeId::of` is not one on the promised toolchain: this is
/// called where two slots are compared, which is a run of a call rather than a constant.
fn type_of<T: Capability + ?Sized>() -> TypeId {
    TypeId::of::<T>()
}

/// How a capability's type is spelled in an error, which is a message for a person and not a check.
fn type_name_of<T: Capability + ?Sized>() -> &'static str {
    type_name::<T>()
}

/// One thing a tool may be handed.
///
/// A trait rather than an enum, and with no implementation in this crate: *which* capabilities exist
/// is the application's decision, because a capability is a handle into the application's own world.
/// purr-kit supplies the mechanism — a typed slot a tool can read — and no opinion about what goes in it.
///
/// Implementing it is one line:
///
/// ```ignore
/// impl Capability for dyn Postgres { const NAME: &'static str = "postgres"; }
/// ```
pub trait Capability: Send + Sync + 'static {
    /// A stable name, used where a tool declares what it needs and in the error that names a gap.
    ///
    /// It is the key of the set and it is unique in the process: two types declaring one name mean one
    /// of them replaces the other, and every tool that declared the replaced one is refused with the
    /// type that holds the name named in the error.
    const NAME: &'static str;

    /// The slot this capability is carried in.
    ///
    /// Defaulted from [`Capability::NAME`] and the type the impl is for, so an impl states the name
    /// once and a tool declares a type rather than repeating a string. An impl that writes its own is
    /// disconnected from the type: a tool asking with that slot is refused as a mismatch, because no
    /// value can be carried by a type that did not provide it.
    const SLOT: CapabilitySlot = CapabilitySlot::of::<Self>();
}

/// A value behind the erasure, and the type that put it there.
///
/// `Arc<dyn Any>` would do until the day the value is unsized: a capability is usually a trait object,
/// and `dyn Any` cannot be downcast to one. A holder generic over the value is a sized type, so
/// `downcast_ref::<Provided<dyn Postgres>>()` works and yields the `Arc` the provider put in.
struct Provided<T: Capability + ?Sized>(Arc<T>);

/// What the map holds: a value whose type is recoverable, which is what a slot is compared against.
trait Erased: Send + Sync {
    fn as_any(&self) -> &dyn Any;

    /// The slot this value fills: the name it is keyed by, and the type that carries it.
    fn slot(&self) -> CapabilitySlot;
}

impl<T: Capability + ?Sized> Erased for Provided<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn slot(&self) -> CapabilitySlot {
        CapabilitySlot::of::<T>()
    }
}

/// The capabilities one caller assembled, one value per name.
///
/// A builder: the caller fills it, hands out a [`CapView`], and stops touching it. The set is what
/// owns the values, which is why it is the only thing that can drop them.
#[derive(Clone, Default)]
pub struct CapSet {
    slots: BTreeMap<&'static str, Arc<dyn Erased>>,
}

impl CapSet {
    /// An empty set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Fill one capability, replacing whatever was under the same name.
    ///
    /// Keyed by [`Capability::NAME`], which is a literal in the crate that defines the capability, so
    /// there is no syntax to get wrong: a name is either the one purr-kit publishes or the one the
    /// application wrote down.
    ///
    /// Infallible on purpose. Providing twice *of one type* is how a caller replaces a value, and a
    /// `Result` would put a `?` on every assembly line to report something the caller did at that line.
    /// Providing twice of *different* types is the substitution that used to be silent: the second value
    /// wins, and the set then refuses — at [`CapSet::unsatisfied`], at [`Registry::unsatisfied`], and at
    /// the call — every tool that declared the first type, naming the type that carries the name now. A
    /// set is never left describing a value it does not hold, which is the part that mattered.
    ///
    /// [`Registry::unsatisfied`]: super::Registry::unsatisfied
    pub fn provide<T: Capability + ?Sized>(&mut self, value: Arc<T>) -> &mut Self {
        self.slots.insert(T::NAME, Arc::new(Provided(value)));
        self
    }

    /// The capability of one type, when this set carries it.
    ///
    /// `None` covers both facts a caller has to tell apart when it matters: nothing under the name, and
    /// the name carried by another type. [`CapSet::unsatisfied`] is where they are told apart, because
    /// an assembly is where the difference is actionable.
    #[must_use]
    pub fn get<T: Capability + ?Sized>(&self) -> Option<&Arc<T>> {
        self.slots
            .get(T::NAME)
            .and_then(|slot| slot.as_any().downcast_ref::<Provided<T>>())
            .map(|slot| &slot.0)
    }

    /// Whether this set carries exactly this slot: the name, by the type that declared it.
    #[must_use]
    pub fn has(&self, slot: CapabilitySlot) -> bool {
        self.slots
            .get(slot.name())
            .is_some_and(|carried| carried.slot() == slot)
    }

    /// The declared capabilities this set cannot serve, sorted by name.
    ///
    /// This is the construction-time check: a caller validates a tool's needs against the set it
    /// built, so a program that cannot serve a tool says so once, at assembly, rather than once per
    /// call. A name carried by another type is on this list and is not an absence — each
    /// [`Unsatisfied`] says which of the two it is, and which type holds the name.
    #[must_use]
    pub fn unsatisfied(&self, needs: &[CapabilitySlot]) -> Vec<Unsatisfied> {
        self.view().unsatisfied(needs)
    }

    /// A view that hands out everything the set holds.
    ///
    /// Not a licence: a tool still reads only the names it declared, because [`CapView::narrowed`] is
    /// how a caller hands one out.
    #[must_use]
    pub fn view(&self) -> CapView<'_> {
        CapView {
            slots: &self.slots,
            allow: None,
        }
    }
}

impl std::fmt::Debug for CapSet {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The values are `dyn Any`: printing them would need a bound this type deliberately does not
        // have, and printing the names is what a reader of a deployment actually needs.
        formatter
            .debug_struct("CapSet")
            .field("names", &self.slots.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// One declared capability a set cannot serve, and what it holds under that name instead.
///
/// The two facts a caller has to tell apart, in one value: nothing reachable is provided under the
/// name — the set lacks it, or a narrowed view was not permitted it — or the name is provided by a
/// type the tool did not ask for. The second is not a gap in the assembly — something was assembled,
/// and it was the wrong thing — so an error that called it absent would send a reader looking for a
/// provider they already wrote. A narrowed-out capability reads as unreachable, because a view that
/// was not permitted the name can hand nothing out under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsatisfied {
    /// The capability that was declared.
    pub slot: CapabilitySlot,
    /// The slot the set fills that name with, when a different type fills it.
    ///
    /// `None` is the absence: nothing is reachable under the name, either because nothing was
    /// provided or because a narrowed view was not permitted it.
    pub carried: Option<CapabilitySlot>,
}

impl fmt::Display for Unsatisfied {
    /// One clause a report can join: the name, and either the absence or the type that is there.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.carried {
            None => write!(
                formatter,
                "{} (not available to this call)",
                self.slot.name()
            ),
            Some(carried) => write!(
                formatter,
                "{} (provided as {}, not {})",
                self.slot.name(),
                (carried.label)(),
                (self.slot.label)()
            ),
        }
    }
}

/// Which names a view may hand out.
///
/// Names rather than slots: narrowing answers "may this call see that name", and the type is settled
/// one layer in — [`CapView::has`] and [`CapView::get`] compare the slot, and `get`'s downcast is the
/// exact check. A slot list here would be a second notion of equality to keep in step with that one,
/// and it could not express anything the lookup does not.
#[derive(Debug, Clone, Default)]
pub struct Allow(Vec<&'static str>);

impl Allow {
    /// Allow exactly the names these capabilities are declared under.
    #[must_use]
    pub fn of(needs: &[CapabilitySlot]) -> Self {
        Self(needs.iter().map(|slot| slot.name()).collect())
    }

    /// Whether a name is allowed.
    #[must_use]
    pub fn permits(&self, name: &str) -> bool {
        self.0.contains(&name)
    }

    /// The names both lists permit.
    fn intersect(&self, other: &Self) -> Self {
        Self(
            self.0
                .iter()
                .copied()
                .filter(|name| other.permits(name))
                .collect(),
        )
    }
}

/// A borrowed, narrowed read view over a [`CapSet`].
///
/// `get::<T>()` rather than one accessor per capability: the type asked for decides which slot is
/// read, so this one shape serves the capabilities an application declares and the ones this crate
/// has never heard of. It is `Clone` rather than `Copy` because narrowing intersects the permitted names into an
/// owned set, so a narrowed view cannot be widened by narrowing it again.
#[derive(Clone)]
pub struct CapView<'a> {
    slots: &'a BTreeMap<&'static str, Arc<dyn Erased>>,
    allow: Option<Allow>,
}

static NO_SLOTS: BTreeMap<&'static str, Arc<dyn Erased>> = BTreeMap::new();

impl<'a> CapView<'a> {
    /// A view that carries nothing.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            slots: &NO_SLOTS,
            allow: None,
        }
    }

    fn permits(&self, name: &str) -> bool {
        match &self.allow {
            None => true,
            Some(allow) => allow.permits(name),
        }
    }

    /// Whether this view can hand out exactly this slot: permitted, and carried by that type.
    ///
    /// Asked before narrowing, so an error can name the capabilities this caller does not carry
    /// rather than the ones the tool asked for.
    #[must_use]
    pub fn has(&self, slot: CapabilitySlot) -> bool {
        self.permits(slot.name())
            && self
                .slots
                .get(slot.name())
                .is_some_and(|carried| carried.slot() == slot)
    }

    /// The declared capabilities this view cannot hand out, sorted by name.
    ///
    /// What a call reports before the tool runs: one nothing was provided under, one provided by
    /// another type (which says so through [`Unsatisfied::carried`]), and one this view was narrowed
    /// to exclude (which reads as unreachable, the same as an absence, because a narrowed view cannot
    /// hand out a name it was not permitted).
    #[must_use]
    pub fn unsatisfied(&self, needs: &[CapabilitySlot]) -> Vec<Unsatisfied> {
        let mut unmet: Vec<Unsatisfied> = needs
            .iter()
            .filter_map(|needed| self.gap(*needed))
            .collect();
        unmet.sort_unstable_by_key(|gap| gap.slot.name());
        unmet.dedup_by_key(|gap| gap.slot.name());
        unmet
    }

    fn gap(&self, slot: CapabilitySlot) -> Option<Unsatisfied> {
        if !self.permits(slot.name()) {
            return Some(Unsatisfied {
                slot,
                carried: None,
            });
        }
        match self.slots.get(slot.name()) {
            None => Some(Unsatisfied {
                slot,
                carried: None,
            }),
            Some(carried) if carried.slot() == slot => None,
            Some(carried) => Some(Unsatisfied {
                slot,
                carried: Some(carried.slot()),
            }),
        }
    }

    /// The capability, when it is both present and permitted.
    ///
    /// # Errors
    ///
    /// The caller does not carry this capability, or did not permit it for this call — or the name it
    /// is provided under is carried by another type, which is reported as the mismatch it is rather
    /// than as an absence.
    pub fn get<T: Capability + ?Sized>(&self) -> Result<&'a Arc<T>> {
        let slot = CapabilitySlot::of::<T>();
        if !self.permits(slot.name()) {
            return Err(absent(slot));
        }
        let Some(carried) = self.slots.get(slot.name()) else {
            return Err(absent(slot));
        };
        match carried.as_any().downcast_ref::<Provided<T>>() {
            Some(value) => Ok(&value.0),
            None => Err(mismatch(slot, carried.slot())),
        }
    }

    /// A view narrowed to the names both this view and `allow` permit.
    ///
    /// Narrowing only ever intersects: a view already narrowed cannot be widened by narrowing it
    /// again, so a tool that re-narrows the binding it was handed cannot reach a name it did not
    /// declare.
    #[must_use]
    pub fn narrowed(&self, allow: &Allow) -> Self {
        let allow = match &self.allow {
            None => allow.clone(),
            Some(existing) => existing.intersect(allow),
        };
        Self {
            slots: self.slots,
            allow: Some(allow),
        }
    }

    /// How many capabilities are reachable.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.allow {
            None => self.slots.len(),
            Some(allow) => self
                .slots
                .keys()
                .copied()
                .filter(|name| allow.permits(name))
                .count(),
        }
    }

    /// Whether nothing is reachable.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The error for a capability a call was not handed: absent, or not declared for this call.
fn absent(slot: CapabilitySlot) -> Error {
    Error::new(
        ErrorKind::Unsupported,
        format!("this call does not carry the {} capability", slot.name()),
    )
    .at(slot.name())
}

/// The error for a name carried by another type: naming both, because the reader has to see which
/// type is in the set and which the tool asked for.
fn mismatch(asked: CapabilitySlot, carried: CapabilitySlot) -> Error {
    Error::new(
        ErrorKind::Unsupported,
        format!(
            "the {} capability is carried by {}, which is not {}",
            asked.name(),
            (carried.label)(),
            (asked.label)()
        ),
    )
    .at(asked.name())
}
