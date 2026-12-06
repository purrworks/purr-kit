/// How a client on the same machine proves it may use an endpoint.
///
/// This is the Unix socket's peer credentials and the loopback debugging token — the two cases where
/// the endpoint is reachable by whoever already has the file mode or the port. A deployed endpoint
/// is authenticated by the gateway in front of it, which passes the connection through once it is
/// satisfied; the crate never sees that decision, and `crate::sandbox::serve::Identity` is how the
/// application states it.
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
