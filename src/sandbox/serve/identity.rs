//! Who a connection is serving.
//!
//! It is not parsed from a header here: a deployed endpoint sits behind a gateway that has already
//! authenticated the caller, and how that gateway tells the application is the application's
//! business. The application hands the [`Identity`] it accepted to
//! [`Endpoint::serve_as`](crate::sandbox::serve::Endpoint::serve_as).

/// Who a connection is serving, as the application that accepted it knows.
///
/// The endpoint uses the name only to keep one identity's boundaries from answering another's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Identity {
    /// The endpoint's single tenant, as [`super::Endpoint::serve`] answers.
    Anonymous,
    /// A caller the application named, as a gateway or a socket credential reported it.
    Named(String),
}
