use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};

use tokio::sync::Mutex;

use super::super::proto::Credential;
use super::Identity;
use crate::sandbox::{Backend, Confine, Sandbox, Session, SessionExit, SessionManager};

/// Everything one endpoint owns across connections.
///
/// A boundary lives here, in the endpoint process's memory: it outlives the connection that opened
/// it, so a reconnecting client can name the same id, and does not outlive an endpoint restart.
pub(super) struct State<B> {
    pub(super) sandbox: Sandbox<B>,
    pub(super) credential: Credential,
    pub(super) boundaries: Mutex<BTreeMap<String, Boundary>>,
    pub(super) sessions: Mutex<BTreeMap<String, Served>>,
    next_id: AtomicU64,
}

/// An open boundary: what it enforces, the manager that runs what lives in it, and whose it is.
pub(super) struct Boundary {
    pub(super) manager: Arc<dyn SessionManager>,
    pub(super) confine: Confine,
    /// Who opened it; a session's owner is this field, read through its boundary id.
    pub(super) owner: Identity,
}

/// One session, and the exit the watcher records when it ends.
pub(super) struct Served {
    pub(super) boundary: String,
    /// The identity that owned the boundary when the session was registered.
    ///
    /// Stamped here so authorization does not resolve the boundary id again later, when a close and
    /// reopen can have given that id to another identity.
    pub(super) owner: Identity,
    /// The boundary manager that ran when the session was registered.
    ///
    /// A boundary id may be reused; the manager behind it is what tells a reopened boundary apart
    /// from the one this session actually belongs to.
    pub(super) manager: Arc<dyn SessionManager>,
    pub(super) session: Arc<dyn Session>,
    pub(super) pid: Option<u32>,
    pub(super) exit: Arc<StdMutex<Option<SessionExit>>>,
}

impl Served {
    /// The exit recorded so far, so a state request never parks on a running session.
    pub(super) fn exit(&self) -> Option<SessionExit> {
        self.exit.lock().ok().and_then(|slot| *slot)
    }
}

impl<B: Backend + 'static> State<B> {
    pub(super) fn new(sandbox: Sandbox<B>, credential: Credential) -> Self {
        Self {
            sandbox,
            credential,
            boundaries: Mutex::new(BTreeMap::new()),
            sessions: Mutex::new(BTreeMap::new()),
            next_id: AtomicU64::new(1),
        }
    }

    /// The next id to try; the caller checks it against the map it is entering.
    pub(super) fn next_id(&self) -> String {
        self.next_id.fetch_add(1, Ordering::Relaxed).to_string()
    }
}

/// Record the session's exit in the slot, so `GET /v1/sessions/{id}` can answer without waiting.
///
/// A wait that fails leaves the slot empty, which reads as still running: a fabricated exit would be
/// indistinguishable from one the host reported.
pub(super) fn watch_exit(session: Arc<dyn Session>, exit: Arc<StdMutex<Option<SessionExit>>>) {
    tokio::spawn(async move {
        let Ok(recorded) = session.wait().await else {
            return;
        };
        if let Ok(mut slot) = exit.lock() {
            *slot = Some(recorded);
        }
    });
}
