//! Starting and managing processes.
//!
//! The seam is **sessions**, not one-shot calls: a backend implements "start, read by cursor, write,
//! signal, wait", and one-shot execution is what a caller does to a session. A backend therefore has
//! one code path instead of two that must stay in step.

use async_trait::async_trait;

use super::{SessionExit, SessionSpec};
use crate::error::{Error, Result};

/// Which output stream a chunk belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionStream {
    /// Standard output.
    Stdout,
    /// Standard error.
    Stderr,
    /// A pty, which merges the two.
    Tty,
}

/// One piece of output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputChunk {
    /// The sequence number this chunk occupies.
    pub seq: u64,
    /// Which stream it came from.
    pub stream: SessionStream,
    /// The bytes, already cut at a UTF-8 boundary by the backend.
    pub bytes: Vec<u8>,
}

/// A page of output, read from a cursor.
///
/// A log rather than a stream: a caller that reconnects — a restarted client, a
/// dropped connection, a supervisor adopting its own process table — resumes from
/// the sequence number it has.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SessionOutput {
    /// The cursor to read from next time.
    pub next_seq: u64,
    /// The chunks after the requested cursor.
    pub chunks: Vec<OutputChunk>,
    /// Whether this host has no more output to give.
    ///
    /// Not "the process exited": a backend may stop reading while something else still holds a pipe,
    /// and [`SessionOutput::tail_lost`] is how it says so. Once this is true for a session it stays
    /// true — the host keeps nothing after it stops reading.
    pub eof: bool,
    /// Output before this position was dropped and can no longer be read.
    ///
    /// A backend with a bounded buffer says so rather than skipping quietly, because a gap that is
    /// not named is a caller that believes it has everything. Local backends always give `None`.
    pub dropped_before: Option<u64>,
    /// The position from which output will never be readable, because the process ended while
    /// something else still held its pipes open.
    ///
    /// A session read forward — the way `collect` drains one — may rely on four things:
    ///
    /// - it appears only on the last page of the session;
    /// - its value is at or after the `next_seq` of the page that carries it;
    /// - a page that carries it carries no chunk at or after that value;
    /// - once a page has carried it, every later page carries the same value and no chunks.
    ///
    /// This is the counterpart to `eof`, not a guess about the future: once a page carries it, the
    /// backend has stopped keeping what its pipes deliver. It is the mirror of
    /// [`SessionOutput::dropped_before`] at the other end of the log: that one names a prefix a
    /// backend had to discard, this one names a tail it had to abandon. `None` is an output that
    /// ended with its process.
    ///
    /// A child that backgrounds a grandchild — `sh -c "sleep 30 &"` — exits with both write ends
    /// still held, so waiting for the pipes to close would park the reader on a process that is
    /// already gone.
    pub tail_lost: Option<u64>,
}

/// How much one `read` asks for when a caller drains a session.
///
/// A ceiling rather than "everything": an unbounded read is a call whose cost is decided by the
/// amount of output, and a session that prints a gigabyte should not arrive in one allocation.
pub(crate) const PAGE_BYTES: usize = 64 * 1024;

/// The most chunks one page may carry.
///
/// A page's byte cap alone does not bound its encoded size: every chunk adds a JSON object around its
/// bytes, so a page of many tiny chunks could exceed what the remote client reads in one answer. A
/// page source stops here and the protocol refuses more, so both halves use the same bound.
#[cfg(any(
    feature = "sandbox-local",
    all(feature = "sandbox-bwrap", target_os = "linux"),
    all(feature = "sandbox-seatbelt", target_os = "macos"),
    feature = "sandbox-remote",
    feature = "sandbox-serve",
))]
pub(crate) const PAGE_CHUNKS: usize = 64;

/// A running session, which owns one process.
#[async_trait]
pub trait Session: Send + Sync {
    /// Its id.
    fn id(&self) -> &str;

    /// Its process id, when it has one.
    fn pid(&self) -> Option<u32>;

    /// Read output after `after_seq`, up to `max_bytes`.
    ///
    /// The cursor is what makes output replayable, so the output outlives the process that wrote it:
    /// a session that has ended still answers, and still answers from the beginning, until the last
    /// handle to it is dropped. What bounds the cost of keeping one is `Resources.max_output_bytes`,
    /// and a cursor that fell past the bound is told so by
    /// [`dropped_before`](SessionOutput::dropped_before) rather than handed a gap.
    ///
    /// There is no call that discards the output early, and the trade is deliberate: output that a
    /// `clear` could delete is output a caller may still ask for, which is the same reason a terminal
    /// scrolls rather than forgets. A caller that does not need it drops the handle.
    async fn read(&self, after_seq: u64, max_bytes: usize) -> Result<SessionOutput>;

    /// Write to its input.
    async fn write(&self, bytes: &[u8]) -> Result<()>;

    /// Close its input after everything has been written.
    async fn close_input(&self) -> Result<()>;

    /// Terminate it.
    async fn terminate(&self) -> Result<()>;

    /// Wait for it to end.
    async fn wait(&self) -> Result<SessionExit>;

    /// Release the handle. Terminates this session's process if it is still running, because a
    /// handle that outlived its process is worse than a handle that ended it.
    ///
    /// It ends the one process the session owns, not anything that process started: see
    /// [`SessionManager::close`].
    async fn close(&self) -> Result<()>;
}

/// The drain loop, on the trait object rather than in the trait.
///
/// A provided `async fn` taking `self: Box<Self>` makes the trait lose its vtable under
/// `async-trait`, and giving up `Box<dyn Session>` to save one method body is the wrong trade. Here
/// it is an inherent method on the boxed object, which is the form a caller holds anyway.
impl dyn Session {
    /// Read to the end, wait for the exit, and close.
    ///
    /// Written once because every caller writes it once, and the one that forgets `close` leaks a
    /// handle while the one that forgets the cursor repeats output.
    ///
    /// # Errors
    ///
    /// A read failed, the exit could not be collected, or the session returned neither output nor a
    /// new cursor. A page that names a [`tail_lost`](SessionOutput::tail_lost) ends the read as an
    /// `eof` page does: the backend has stopped keeping what its pipes deliver, so waiting for
    /// another page would be the hang this loop exists to avoid.
    pub async fn collect(self: Box<Self>) -> Result<(SessionExit, SessionOutput)> {
        let mut collected = SessionOutput::default();
        // The drain and the close are separated so a read or wait failure still releases the handle:
        // returning early through `?` used to leave the process or the remote session behind.
        let drained: Result<(SessionExit, SessionOutput)> = async {
            let exit = loop {
                let asked = collected.next_seq;
                let page = self.read(asked, PAGE_BYTES).await?;

                // A backend that dropped output says so on the page. It is carried up rather than
                // discarded: an output that reports no gap is an output a caller believes is whole.
                if let Some(before) = page.dropped_before {
                    collected.dropped_before = Some(
                        collected
                            .dropped_before
                            .map_or(before, |seen| seen.max(before)),
                    );
                }

                // A page that names a tail is an end even when the backend did not also claim `eof`:
                // it has stopped keeping output, so there is no page after it to wait for.
                let ended = page.eof || page.tail_lost.is_some();

                // Reading forever is worse than failing: a page that does not advance the cursor —
                // whether or not it carried chunks — would append without bound, and `<=` also
                // catches one that walked backwards.
                if !ended && page.next_seq <= asked {
                    let message = if page.chunks.is_empty() {
                        "the session returned neither output nor a new cursor"
                    } else {
                        "the session returned chunks without advancing its cursor"
                    };
                    return Err(Error::internal(message).at("read"));
                }

                collected.next_seq = page.next_seq;
                // The earliest loss is the one that describes the whole: a later page cannot lose output
                // that an earlier one already reported as gone.
                collected.tail_lost = match (collected.tail_lost, page.tail_lost) {
                    (Some(seen), Some(lost)) => Some(seen.min(lost)),
                    (seen, lost) => seen.or(lost),
                };
                collected.chunks.extend(page.chunks);
                if ended {
                    break self.wait().await?;
                }
            };
            collected.eof = true;
            Ok((exit, collected))
        }
        .await;
        match drained {
            Ok((exit, output)) => {
                self.close().await?;
                Ok((exit, output))
            }
            Err(error) => {
                // Attempt cleanup without letting a cleanup failure replace the original error.
                let _ = self.close().await;
                Err(error)
            }
        }
    }
}

/// A snapshot of one managed session, as [`SessionManager::list`] reports it.
///
/// The specification is deliberately reduced: `env` never leaves the session it
/// belongs to, so a listing cannot become a credential dump.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionInfo {
    /// Which session.
    pub id: String,
    /// The command line the caller asked for.
    ///
    /// A host's own wrapper — mounts, a profile or a proxy bridge — is not shown here, so a
    /// listing cannot expose a token the wrapper carries.
    pub argv: Vec<String>,
    /// Its process id.
    pub pid: Option<u32>,
    /// Whether it is still running.
    pub running: bool,
    /// How it ended, when it has.
    pub exit: Option<SessionExit>,
}

/// One boundary, and every session inside it.
///
/// Held behind an `Arc` because a handle is shared, which is why `close` takes `&self` rather than
/// consuming the manager: closing is something two holders may both ask for.
#[async_trait]
pub trait SessionManager: Send + Sync {
    /// Start one session under the confine this manager was opened with.
    ///
    /// Starting after [`SessionManager::close`] is an error, never a silent restart of the boundary
    /// the caller just released.
    async fn start(&self, spec: SessionSpec) -> Result<Box<dyn Session>>;

    /// Everything still running, when the backend can see it.
    ///
    /// An empty list means "no reliable source", which is why the doc says so: a caller asking
    /// whether it left anything behind needs to read this as "unknown at worst", not as "nothing".
    /// A backend keeps its own bookkeeping, so a session that has ended may stay listed until that
    /// backend forgets it, with `running: false` and `exit` set; the handle answers `wait` either way.
    /// After [`SessionManager::close`] it is always empty.
    async fn list(&self) -> Result<Vec<SessionInfo>>;

    /// Terminate one session by id.
    async fn terminate(&self, id: &str) -> Result<()>;

    /// Release the boundary and the sessions inside it. Idempotent.
    ///
    /// A session is one process this manager started, so a process that process started is not one
    /// of them and is not reached here: see [`Session::close`].
    async fn close(&self) -> Result<()>;
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;
    use crate::error::{Error, ErrorKind};
    use crate::sandbox::{ExitReason, SessionSpec};

    /// What was done to a session, kept outside it so a test can read it after `collect` consumed it.
    #[derive(Default)]
    struct Counted {
        reads: AtomicUsize,
        waits: AtomicUsize,
        closes: AtomicUsize,
    }

    /// A session that answers two pages, the second ending the output.
    struct TwoPages(Arc<Counted>);

    #[async_trait]
    impl Session for TwoPages {
        fn id(&self) -> &str {
            "s1"
        }

        fn pid(&self) -> Option<u32> {
            Some(42)
        }

        async fn read(&self, _after_seq: u64, _max: usize) -> Result<SessionOutput> {
            let page = self.0.reads.fetch_add(1, Ordering::SeqCst);
            let chunk = |seq: u64, bytes: &[u8]| OutputChunk {
                seq,
                stream: SessionStream::Stdout,
                bytes: bytes.to_vec(),
            };
            Ok(if page == 0 {
                SessionOutput {
                    next_seq: 1,
                    chunks: vec![chunk(0, b"first ")],
                    eof: false,
                    dropped_before: None,
                    tail_lost: None,
                }
            } else {
                SessionOutput {
                    next_seq: 2,
                    chunks: vec![chunk(1, b"second")],
                    eof: true,
                    dropped_before: None,
                    tail_lost: None,
                }
            })
        }

        async fn write(&self, _bytes: &[u8]) -> Result<()> {
            Ok(())
        }

        async fn close_input(&self) -> Result<()> {
            Ok(())
        }

        async fn terminate(&self) -> Result<()> {
            Ok(())
        }

        async fn wait(&self) -> Result<SessionExit> {
            self.0.waits.fetch_add(1, Ordering::SeqCst);
            Ok(SessionExit {
                code: Some(0),
                signal: None,
                reason: ExitReason::Exited,
            })
        }

        async fn close(&self) -> Result<()> {
            self.0.closes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    /// A manager whose only real state is whether it was closed.
    struct Closable {
        closed: AtomicBool,
    }

    #[async_trait]
    impl SessionManager for Closable {
        async fn start(&self, _spec: SessionSpec) -> Result<Box<dyn Session>> {
            if self.closed.load(Ordering::SeqCst) {
                return Err(Error::new(ErrorKind::Conflict, "this manager is closed"));
            }
            Ok(Box::new(TwoPages(Arc::default())))
        }

        async fn list(&self) -> Result<Vec<SessionInfo>> {
            if self.closed.load(Ordering::SeqCst) {
                return Ok(Vec::new());
            }
            Ok(vec![SessionInfo {
                id: "s1".to_owned(),
                argv: vec!["echo".to_owned()],
                pid: Some(42),
                running: true,
                exit: None,
            }])
        }

        async fn terminate(&self, _id: &str) -> Result<()> {
            Ok(())
        }

        async fn close(&self) -> Result<()> {
            self.closed.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_collected_session_reads_to_the_end_and_closes() {
        let counted = Arc::new(Counted::default());
        let session: Box<dyn Session> = Box::new(TwoPages(Arc::clone(&counted)));

        let (exit, output) = session.collect().await.unwrap();

        assert_eq!(counted.reads.load(Ordering::SeqCst), 2, "both pages read");
        assert_eq!(
            output.chunks.len(),
            2,
            "output from the first page is kept, not replaced"
        );
        let text: Vec<u8> = output
            .chunks
            .iter()
            .flat_map(|chunk| chunk.bytes.clone())
            .collect();
        assert_eq!(text, b"first second".to_vec());
        assert_eq!(output.next_seq, 2, "the cursor follows the last page");
        assert!(output.eof);
        assert_eq!(
            counted.waits.load(Ordering::SeqCst),
            1,
            "waited exactly once"
        );
        assert_eq!(
            counted.closes.load(Ordering::SeqCst),
            1,
            "closed exactly once"
        );
        assert_eq!(exit.code, Some(0));
    }

    #[tokio::test]
    async fn a_closed_manager_refuses_a_new_session() {
        let manager = Closable {
            closed: AtomicBool::new(false),
        };
        assert_eq!(manager.list().await.unwrap().len(), 1, "it sees its own");
        assert!(manager.start(SessionSpec::default()).await.is_ok());

        manager.close().await.unwrap();
        manager.close().await.unwrap();

        assert!(
            manager.list().await.unwrap().is_empty(),
            "a closed manager cannot see inside a boundary it released"
        );
        let error = manager.start(SessionSpec::default()).await.err().unwrap();
        assert_eq!(error.kind, ErrorKind::Conflict);
    }

    /// A session that reports a gap on its first page.
    struct Gapped;

    #[async_trait]
    impl Session for Gapped {
        fn id(&self) -> &str {
            "gapped"
        }

        fn pid(&self) -> Option<u32> {
            None
        }

        async fn read(&self, after_seq: u64, _max: usize) -> Result<SessionOutput> {
            if after_seq == 0 {
                return Ok(SessionOutput {
                    next_seq: 40,
                    chunks: vec![OutputChunk {
                        seq: 39,
                        stream: SessionStream::Stdout,
                        bytes: b"late".to_vec(),
                    }],
                    eof: false,
                    dropped_before: Some(39),
                    tail_lost: None,
                });
            }
            Ok(SessionOutput {
                next_seq: after_seq + 1,
                chunks: Vec::new(),
                eof: true,
                dropped_before: None,
                tail_lost: None,
            })
        }

        async fn write(&self, _bytes: &[u8]) -> Result<()> {
            Ok(())
        }

        async fn close_input(&self) -> Result<()> {
            Ok(())
        }

        async fn terminate(&self) -> Result<()> {
            Ok(())
        }

        async fn wait(&self) -> Result<SessionExit> {
            Ok(SessionExit {
                code: Some(0),
                signal: None,
                reason: ExitReason::Exited,
            })
        }

        async fn close(&self) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_collected_output_keeps_the_gap_a_backend_reported() {
        // The failure this guards: `collect` concatenates pages, and a gap that is not carried up is
        // an output a caller will read as complete.
        let session: Box<dyn Session> = Box::new(Gapped);
        let (_, output) = session.collect().await.unwrap();
        assert_eq!(
            output.dropped_before,
            Some(39),
            "the gap survives collection"
        );
        assert_eq!(output.chunks.len(), 1);
    }

    /// A session whose final page names a tail without also claiming `eof`.
    struct TailWithoutEof;

    #[async_trait]
    impl Session for TailWithoutEof {
        fn id(&self) -> &str {
            "tail"
        }

        fn pid(&self) -> Option<u32> {
            None
        }

        async fn read(&self, after_seq: u64, _max: usize) -> Result<SessionOutput> {
            Ok(SessionOutput {
                next_seq: after_seq,
                chunks: Vec::new(),
                eof: false,
                dropped_before: None,
                tail_lost: Some(after_seq),
            })
        }

        async fn write(&self, _bytes: &[u8]) -> Result<()> {
            Ok(())
        }

        async fn close_input(&self) -> Result<()> {
            Ok(())
        }

        async fn terminate(&self) -> Result<()> {
            Ok(())
        }

        async fn wait(&self) -> Result<SessionExit> {
            Ok(SessionExit {
                code: Some(0),
                signal: None,
                reason: ExitReason::Exited,
            })
        }

        async fn close(&self) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_page_that_names_a_tail_ends_the_read_without_claiming_eof() {
        // The failure this guards: `collect` read the end from `eof` alone, so a page that named a
        // tail and carried no output was the "neither output nor a new cursor" error rather than the
        // end the backend had just announced.
        let session: Box<dyn Session> = Box::new(TailWithoutEof);
        let (_, output) = session.collect().await.unwrap();
        assert_eq!(output.tail_lost, Some(0), "the coordinate is carried up");
        assert_eq!(output.next_seq, 0, "a lost tail adds no output");
        assert!(output.eof, "a collected output that ended says so");
    }

    /// A session that never makes progress.
    struct Stuck;

    #[async_trait]
    impl Session for Stuck {
        fn id(&self) -> &str {
            "stuck"
        }

        fn pid(&self) -> Option<u32> {
            None
        }

        async fn read(&self, after_seq: u64, _max: usize) -> Result<SessionOutput> {
            Ok(SessionOutput {
                next_seq: after_seq,
                chunks: Vec::new(),
                eof: false,
                dropped_before: None,
                tail_lost: None,
            })
        }

        async fn write(&self, _bytes: &[u8]) -> Result<()> {
            Ok(())
        }

        async fn close_input(&self) -> Result<()> {
            Ok(())
        }

        async fn terminate(&self) -> Result<()> {
            Ok(())
        }

        async fn wait(&self) -> Result<SessionExit> {
            Err(Error::internal("never reached"))
        }

        async fn close(&self) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_session_that_makes_no_progress_fails_instead_of_looping() {
        let session: Box<dyn Session> = Box::new(Stuck);
        let error = session.collect().await.unwrap_err();
        assert_eq!(error.field.as_deref(), Some("read"));
        assert!(error.message.contains("neither output"), "{error:?}");
    }

    /// A session whose read, wait and close outcomes a test chooses.
    struct Failing {
        counted: Arc<Counted>,
        read: bool,
        wait: bool,
        close: bool,
    }

    #[async_trait]
    impl Session for Failing {
        fn id(&self) -> &str {
            "failing"
        }

        fn pid(&self) -> Option<u32> {
            None
        }

        async fn read(&self, after_seq: u64, _max: usize) -> Result<SessionOutput> {
            self.counted.reads.fetch_add(1, Ordering::SeqCst);
            if self.read {
                return Err(Error::new(ErrorKind::Unavailable, "read failed").at("read"));
            }
            Ok(SessionOutput {
                next_seq: after_seq,
                chunks: Vec::new(),
                eof: true,
                dropped_before: None,
                tail_lost: None,
            })
        }

        async fn write(&self, _bytes: &[u8]) -> Result<()> {
            Ok(())
        }

        async fn close_input(&self) -> Result<()> {
            Ok(())
        }

        async fn terminate(&self) -> Result<()> {
            Ok(())
        }

        async fn wait(&self) -> Result<SessionExit> {
            self.counted.waits.fetch_add(1, Ordering::SeqCst);
            if self.wait {
                return Err(Error::new(ErrorKind::Unavailable, "wait failed").at("wait"));
            }
            Ok(SessionExit {
                code: Some(0),
                signal: None,
                reason: ExitReason::Exited,
            })
        }

        async fn close(&self) -> Result<()> {
            self.counted.closes.fetch_add(1, Ordering::SeqCst);
            if self.close {
                return Err(Error::internal("close failed").at("close"));
            }
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_read_failure_still_closes_the_session_and_keeps_its_own_error() {
        let counted = Arc::new(Counted::default());
        let session: Box<dyn Session> = Box::new(Failing {
            counted: Arc::clone(&counted),
            read: true,
            wait: false,
            close: true,
        });

        let error = session.collect().await.unwrap_err();

        assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("read"), "{error:?}");
        assert!(error.message.contains("read failed"), "{error:?}");
        assert_eq!(
            counted.closes.load(Ordering::SeqCst),
            1,
            "a failed read still releases the session handle"
        );
    }

    #[tokio::test]
    async fn a_wait_failure_still_closes_the_session_and_keeps_its_own_error() {
        let counted = Arc::new(Counted::default());
        let session: Box<dyn Session> = Box::new(Failing {
            counted: Arc::clone(&counted),
            read: false,
            wait: true,
            close: true,
        });

        let error = session.collect().await.unwrap_err();

        assert_eq!(error.kind, ErrorKind::Unavailable, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("wait"), "{error:?}");
        assert!(error.message.contains("wait failed"), "{error:?}");
        assert_eq!(
            counted.closes.load(Ordering::SeqCst),
            1,
            "a failed wait still releases the session handle"
        );
    }

    #[tokio::test]
    async fn a_close_failure_is_returned_when_collection_succeeded() {
        let counted = Arc::new(Counted::default());
        let session: Box<dyn Session> = Box::new(Failing {
            counted: Arc::clone(&counted),
            read: false,
            wait: false,
            close: true,
        });

        let error = session.collect().await.unwrap_err();

        assert_eq!(error.kind, ErrorKind::Internal, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("close"), "{error:?}");
        assert_eq!(counted.closes.load(Ordering::SeqCst), 1);
    }

    /// A session that keeps returning chunks without ever advancing its cursor.
    struct EndlessChunks(Arc<Counted>);

    #[async_trait]
    impl Session for EndlessChunks {
        fn id(&self) -> &str {
            "endless"
        }

        fn pid(&self) -> Option<u32> {
            None
        }

        async fn read(&self, _after_seq: u64, _max: usize) -> Result<SessionOutput> {
            self.0.reads.fetch_add(1, Ordering::SeqCst);
            Ok(SessionOutput {
                next_seq: 0,
                chunks: vec![OutputChunk {
                    seq: 0,
                    stream: SessionStream::Stdout,
                    bytes: b"stuck".to_vec(),
                }],
                eof: false,
                dropped_before: None,
                tail_lost: None,
            })
        }

        async fn write(&self, _bytes: &[u8]) -> Result<()> {
            Ok(())
        }

        async fn close_input(&self) -> Result<()> {
            Ok(())
        }

        async fn terminate(&self) -> Result<()> {
            Ok(())
        }

        async fn wait(&self) -> Result<SessionExit> {
            Ok(SessionExit {
                code: Some(0),
                signal: None,
                reason: ExitReason::Exited,
            })
        }

        async fn close(&self) -> Result<()> {
            self.0.closes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_page_with_chunks_but_no_new_cursor_fails_instead_of_appending() {
        let counted = Arc::new(Counted::default());
        let session: Box<dyn Session> = Box::new(EndlessChunks(Arc::clone(&counted)));

        let error = session.collect().await.unwrap_err();

        assert_eq!(error.field.as_deref(), Some("read"), "{error:?}");
        assert!(error.message.contains("advancing"), "{error:?}");
        assert_eq!(
            counted.reads.load(Ordering::SeqCst),
            1,
            "the first page that does not advance the cursor ends the drain"
        );
        assert_eq!(counted.closes.load(Ordering::SeqCst), 1);
    }
}
