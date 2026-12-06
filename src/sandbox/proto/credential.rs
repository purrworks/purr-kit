/// How a client proves it may use an endpoint.
///
/// Deliberately not `Debug`: a token is a secret, and a derived `Debug` is one `{:?}` away from a log
/// line. A caller that needs to print one has to reach into the variant and decide.
#[derive(Clone, PartialEq, Eq)]
pub enum Credential {
    /// No credential: the transport itself is the proof, as a Unix socket's file mode is.
    None,
    /// A bearer token, sent as `Authorization: Bearer <token>`.
    Bearer(String),
}
