//! Progress notifications for one MCP connection, buffered until a call subscribes and bounded so a
//! server cannot make the connection hold an unbounded queue.
//!
//! Notifications and the response travel over one ordered wire, but rmcp dispatches each notification
//! to a spawned task before it delivers the response. A notification can therefore arrive at the
//! handler before the caller has subscribed to its token, or just after the response woke the caller.
//! This hub keeps a small queue for a token that has no subscriber yet and a bounded channel for a
//! subscriber, so the early and tail notifications are not lost in the scheduler race. A token is
//! remembered as closed for a bounded window after its call settles, so late notifications for a
//! finished call are dropped instead of accumulating.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rmcp::model::{ProgressNotificationParam, ProgressToken};
use tokio::sync::mpsc;

/// How many notifications one token may buffer before a subscriber arrives, and how many its active
/// channel may queue. A progress stream is observational; a server that floods past this is dropped
/// rather than allowed to grow without bound.
const BUFFER_LIMIT: usize = 1024;

/// How many recently closed tokens are remembered to discard notifications that arrive after their
/// call settled.
const CLOSED_LIMIT: usize = 4096;

/// The per-connection progress router.
#[derive(Clone)]
pub(super) struct ProgressHub {
    inner: Arc<Mutex<Hub>>,
}

#[derive(Default)]
struct Hub {
    /// Active subscriptions by progress token.
    active: HashMap<ProgressToken, mpsc::Sender<ProgressNotificationParam>>,
    /// Notifications that arrived before their call subscribed.
    pending: HashMap<ProgressToken, VecDeque<ProgressNotificationParam>>,
    /// Tokens whose call already settled; late notifications for these are discarded.
    closed: HashSet<ProgressToken>,
    /// Bounded FIFO of closed tokens so the set above cannot grow forever.
    closed_order: VecDeque<ProgressToken>,
}

impl ProgressHub {
    /// A hub with no subscribers yet.
    pub(super) fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(Hub::default())),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Hub> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Deliver one notification from the server.
    ///
    /// If a caller is subscribed, the notification is sent through its bounded channel and the
    /// handler waits for room rather than dropping it. Before a subscriber exists it is kept in a
    /// bounded per-token queue for [`ProgressSubscription`] to drain; beyond that bound the newest
    /// notification is dropped because progress is observational.
    pub(super) async fn deliver(&self, notification: ProgressNotificationParam) {
        let token = notification.progress_token.clone();
        let sender = {
            let mut hub = self.lock();
            if hub.closed.contains(&token) {
                return;
            }
            if let Some(sender) = hub.active.get(&token) {
                Some(sender.clone())
            } else {
                let queue = hub.pending.entry(token).or_default();
                if queue.len() < BUFFER_LIMIT {
                    queue.push_back(notification);
                }
                return;
            }
        };
        if let Some(sender) = sender {
            let _ = sender.send(notification).await;
        }
    }

    /// Subscribe to one token's notifications, returning any notifications that arrived before the
    /// subscription was registered in order ahead of the live channel.
    pub(super) fn subscribe(&self, token: ProgressToken) -> ProgressSubscription {
        let (sender, receiver) = mpsc::channel(BUFFER_LIMIT);
        let mut hub = self.lock();
        hub.closed.remove(&token);
        if let Some(queued) = hub.pending.remove(&token) {
            for notification in queued {
                if sender.try_send(notification).is_err() {
                    break;
                }
            }
        }
        hub.active.insert(token.clone(), sender);
        ProgressSubscription {
            receiver,
            hub: self.clone(),
            token,
        }
    }

    /// Forget one call's subscription and discard its queued and late notifications.
    pub(super) fn finish(&self, token: &ProgressToken) {
        let mut hub = self.lock();
        hub.active.remove(token);
        hub.pending.remove(token);
        if hub.closed.insert(token.clone()) {
            hub.closed_order.push_back(token.clone());
            while hub.closed.len() > CLOSED_LIMIT {
                if let Some(oldest) = hub.closed_order.pop_front() {
                    hub.closed.remove(&oldest);
                }
            }
        }
    }

    /// Whether nothing is subscribed or buffered, for tests that assert cleanup.
    #[cfg(test)]
    pub(super) fn is_idle(&self) -> bool {
        let hub = self.lock();
        hub.active.is_empty() && hub.pending.is_empty()
    }

    /// Whether two handles share one connection hub, for the reconnect isolation test.
    #[cfg(test)]
    pub(super) fn shares_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

/// One call's receiver for a progress token. Dropping it unregisters the token.
pub(super) struct ProgressSubscription {
    receiver: mpsc::Receiver<ProgressNotificationParam>,
    hub: ProgressHub,
    token: ProgressToken,
}

impl ProgressSubscription {
    /// Take one already-buffered notification, if any.
    pub(super) fn try_recv(&mut self) -> Option<ProgressNotificationParam> {
        self.receiver.try_recv().ok()
    }

    /// Wait for the next notification for this token.
    pub(super) async fn recv(&mut self) -> Option<ProgressNotificationParam> {
        self.receiver.recv().await
    }
}

impl Drop for ProgressSubscription {
    fn drop(&mut self) {
        self.hub.finish(&self.token);
    }
}
