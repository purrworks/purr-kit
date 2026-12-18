//! One session handle: the process, the output cursor and the input side.

use std::sync::Arc;

use async_trait::async_trait;
use tokio::io::AsyncWriteExt;

use super::process::{Input, Run, input_error};
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::{SessionExit, SessionOutput};

/// One process, and every handle that ends it.
///
/// A clone is a second handle on the same process rather than a second process: the manager holds one
/// so `list`, `terminate` and `close` act on the sessions a caller started.
#[derive(Clone)]
pub(super) struct Session {
    id: String,
    /// The caller's own command line, kept for listings rather than the host's wrapped launch
    /// argv: a wrapper may carry a boundary token that a listing must not expose.
    argv: Vec<String>,
    pid: u32,
    run: Arc<Run>,
}

impl Session {
    /// One handle on one running process.
    ///
    /// A constructor rather than a struct literal, so the fields stay private: the manager starts a
    /// process and hands it over, and has no business reading what the session keeps about it.
    pub(super) fn new(id: String, argv: Vec<String>, pid: u32, run: Arc<Run>) -> Self {
        Self { id, argv, pid, run }
    }

    /// The handle's own id, for the manager's table.
    pub(super) fn key(&self) -> &str {
        &self.id
    }

    /// What the manager records for a listing, without reading the session's fields.
    pub(super) fn snapshot(&self) -> (String, Vec<String>, u32) {
        (self.id.clone(), self.argv.clone(), self.pid)
    }

    /// The process this handle speaks for, by reference to the one `Arc` that owns it.
    ///
    /// A clone is what lets the manager drop its table before it awaits a process: a guard held across
    /// an await is a future that cannot be sent to another thread.
    pub(super) fn process(&self) -> &Arc<Run> {
        &self.run
    }
}

#[async_trait]
impl crate::sandbox::Session for Session {
    fn id(&self) -> &str {
        &self.id
    }

    fn pid(&self) -> Option<u32> {
        Some(self.pid)
    }

    /// Wait for output after the cursor, or for the output to end.
    ///
    /// The wait is on the log rather than on the pipes, so a page arrives as a task pushes one instead
    /// of as a pipe read returns: two pumps write into one log in the order they read.
    async fn read(&self, after_seq: u64, max_bytes: usize) -> Result<SessionOutput> {
        self.run.wait_for_output(after_seq, max_bytes).await
    }

    async fn write(&self, bytes: &[u8]) -> Result<()> {
        let mut input = self.run.lock_stdin().await;
        match &mut *input {
            Input::Open(stdin) => {
                stdin.write_all(bytes).await.map_err(input_error)?;
                stdin.flush().await.map_err(input_error)
            }
            Input::Absent => Err(Error::unsupported("this session has no input side").at("stdin")),
            Input::Closed => {
                Err(Error::new(ErrorKind::Conflict, "this session's input is closed").at("stdin"))
            }
        }
    }

    async fn close_input(&self) -> Result<()> {
        // Dropping the handle is the close: the write end of the pipe going away is what a child reads
        // as the end of its input. A write holds the handle while it is in the pipe, and a write to a
        // child that is not reading parks there with a full pipe, so this does not queue behind one —
        // it answers, because "a write is in flight" is a fact the caller can act on and a hang is not.
        let Some(mut input) = self.run.try_lock_stdin() else {
            return Err(Error::new(
                ErrorKind::Conflict,
                "a write is in flight, so the input cannot be closed yet",
            )
            .at("stdin"));
        };
        input.close();
        Ok(())
    }

    async fn terminate(&self) -> Result<()> {
        self.run.terminate().await
    }

    async fn wait(&self) -> Result<SessionExit> {
        self.run.wait_for_exit().await
    }

    async fn close(&self) -> Result<()> {
        // The process is ended before the input is closed, because a `write` parked in `write_all`
        // holds the input side: closing it first would wait for a child that never reads, while
        // ending the process drops the read end and releases the writer.
        self.run.terminate().await?;
        // The input is waited for here rather than asked about, and that is the one difference from
        // `close_input`: answering `Conflict` is right for a caller who can choose to retry, and wrong
        // for a release that has already ended the process. The writer still holding the input is
        // unpolled rather than stuck — the read end is gone, so its next write fails and it drops the
        // handle — which bounds this wait by a task the runtime will run.
        let mut input = self.run.lock_stdin().await;
        input.close();
        Ok(())
    }
}

// The gate is on the module rather than on the test, because the only test here spawns a program Unix
// has: a `#[cfg(test)]` module whose every item is gated leaves its imports and its `expect` unused
// where they are compiled out, and this crate denies that warning.
#[cfg(all(test, unix))]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use std::process::Stdio;
    use std::time::Duration;

    use super::super::process::reap;
    use super::*;
    use crate::sandbox::Session as _;

    #[tokio::test]
    async fn a_close_waits_for_an_input_a_write_still_holds() {
        // The guard is taken here rather than left to a write parked in a full pipe, because that
        // parking is what the scheduler only sometimes produces: this is the ordering macOS CI lost, and
        // holding the lock is the same state without the luck.
        let mut child = tokio::process::Command::new("sleep")
            .arg("30")
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        let stdin = child.stdin.take().unwrap();
        let (run, killed) = Run::new(Some(stdin), 4096, "held".to_owned());
        tokio::spawn(reap(child, killed, Arc::clone(&run)));
        let session = Session::new(
            "held".to_owned(),
            vec!["sleep".to_owned()],
            pid,
            Arc::clone(&run),
        );

        let held = run.lock_stdin().await;
        let mut closing = tokio::spawn(async move { session.close().await });

        let answered = tokio::time::timeout(Duration::from_millis(500), &mut closing).await;
        assert!(
            answered.is_err(),
            "close ended the process, so it must wait for an input no write can keep: {:?}",
            answered.map(|joined| joined.unwrap())
        );

        drop(held);
        closing.await.unwrap().unwrap();
    }
}
