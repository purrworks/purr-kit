use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, Weak};

use tokio::sync::Mutex;

use super::super::proto::Credential;
use super::Identity;
use crate::error::Error;
use crate::sandbox::{Backend, Confine, Sandbox, Session, SessionExit, SessionManager};

/// How many ended sessions the endpoint keeps before forgetting the oldest.
///
/// An ended session stays readable for its output until its client closes it, but a client that
/// never closes one must not make the endpoint hold every log it ever produced. Once this many
/// sessions have ended, the oldest tombstones are pruned; a pruned id is gone like a closed one.
pub(super) const MAX_ENDED_SESSIONS: usize = 64;

/// How a session ended: a real exit, or a wait that could not collect one.
#[derive(Clone, Debug)]
pub(super) enum Ending {
    /// The host reported how the process ended.
    Exit(SessionExit),
    /// The host's wait failed; the session is no longer running, but no exit is known.
    Failed(Error),
}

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
    ended_sequence: AtomicU64,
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
    /// The terminal state and the sequence that ordered it for pruning.
    pub(super) ending: Arc<StdMutex<Option<(u64, Ending)>>>,
}

impl Served {
    /// How this session ended, if it has, so a state request never parks on a running session.
    pub(super) fn ending(&self) -> Option<Ending> {
        self.ending
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().map(|(_, ending)| ending.clone()))
    }

    /// The pruning order of this session's ending, when it has one.
    fn ending_sequence(&self) -> Option<u64> {
        self.ending
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().map(|(sequence, _)| *sequence))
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
            ended_sequence: AtomicU64::new(0),
        }
    }

    /// The next ending's pruning order.
    fn next_ending_sequence(&self) -> u64 {
        self.ended_sequence.fetch_add(1, Ordering::Relaxed)
    }

    /// The next id to try; the caller checks it against the map it is entering.
    pub(super) fn next_id(&self) -> String {
        self.next_id.fetch_add(1, Ordering::Relaxed).to_string()
    }
}

/// Record the session's terminal state, so `GET /v1/boundaries/{boundary}/sessions/{id}` can answer
/// without waiting.
///
/// A failed wait is recorded as [`Ending::Failed`] rather than leaving the slot empty, because an
/// empty slot reads as still running and a client would poll forever. The watcher also prunes the
/// oldest ended sessions when the bounded tombstone table is full.
pub(super) fn watch_exit<B: Backend + 'static>(
    state: Weak<State<B>>,
    session: Arc<dyn Session>,
    ending: Arc<StdMutex<Option<(u64, Ending)>>>,
) {
    tokio::spawn(async move {
        let outcome = session.wait().await;
        let Some(state) = state.upgrade() else {
            return;
        };
        let recorded = match outcome {
            Ok(exit) => Ending::Exit(exit),
            Err(error) => Ending::Failed(error),
        };
        let sequence = state.next_ending_sequence();
        if let Ok(mut slot) = ending.lock() {
            *slot = Some((sequence, recorded));
        }
        state.prune_ended().await;
    });
}

impl<B: Backend + 'static> State<B> {
    /// Keep at most [`MAX_ENDED_SESSIONS`] tombstones, dropping the oldest endings.
    async fn prune_ended(&self) {
        let mut sessions = self.sessions.lock().await;
        let mut ended: Vec<(u64, String)> = sessions
            .iter()
            .filter_map(|(id, served)| {
                served
                    .ending_sequence()
                    .map(|sequence| (sequence, id.clone()))
            })
            .collect();
        if ended.len() <= MAX_ENDED_SESSIONS {
            return;
        }
        ended.sort_by_key(|(sequence, _)| *sequence);
        let remove = ended.len() - MAX_ENDED_SESSIONS;
        for (_, id) in ended.into_iter().take(remove) {
            sessions.remove(&id);
        }
    }
}
