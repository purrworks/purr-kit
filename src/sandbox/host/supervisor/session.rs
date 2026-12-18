//! One session handle: the process, the output cursor and the input side.

use std::io;
use std::sync::Arc;

use async_trait::async_trait;
use tokio::io::AsyncWriteExt;

use super::process::{Input, Run, input_error};
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::{SessionExit, SessionOutput};

/// The error a write reports when `close` asked the input side back.
///
/// Spelled through `input_error` so it keeps the same `Conflict` at `stdin` a write into an ended
/// process already answers.
fn cancelled_input() -> Error {
    input_error(io::Error::new(
        io::ErrorKind::BrokenPipe,
        "the input side is closing",
    ))
}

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
                let mut cancelled = self.run.stdin_cancelled();
                if *cancelled.borrow_and_update() {
                    return Err(cancelled_input());
                }
                // A write parks in a full pipe while it holds this lock, so `close` cancels first: a
                // descendant that keeps the read end open cannot make the handle wait forever.
                tokio::select! {
                    biased;
                    _ = cancelled.changed() => Err(cancelled_input()),
                    result = async {
                        stdin.write_all(bytes).await.map_err(input_error)?;
                        stdin.flush().await.map_err(input_error)
                    } => result,
                }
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
        // Cancel any write parked in the pipe first, so a descendant that inherited the read end
        // cannot keep the input lock held while the process is already gone.
        self.run.cancel_stdin();
        // The process is ended before the input is closed, because a `write` parked in `write_all`
        // holds the input side: closing it first would wait for a child that never reads, while
        // ending the process drops the read end and releases the writer. A failure to end it still
        // releases the input side rather than leaving the handle half-closed.
        let outcome = self.run.terminate().await;
        // The input is waited for here rather than asked about, and that is the one difference from
        // `close_input`: answering `Conflict` is right for a caller who can choose to retry, and wrong
        // for a release that has already ended the process. The cancellation above wakes a writer
        // parked in a full pipe even when a descendant still holds the read end, so this wait is
        // bounded by a task the runtime will run rather than by the descendant's lifetime.
        let mut input = self.run.lock_stdin().await;
        input.close();
        outcome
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
    #![expect(
        clippy::expect_used,
        reason = "a deadline that expires is the failure the test is looking for, so it is a panic too"
    )]

    use std::process::Stdio;
    use std::time::Duration;

    use std::sync::Weak;

    use super::super::process::{pump, reap};
    use super::*;
    use crate::sandbox::{Session as _, SessionStream};

    /// Wait for every pump handle on a run to go away, failing rather than hanging a test that leaks.
    async fn wait_until_run_is_dropped(weak: Weak<Run>) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while weak.upgrade().is_some() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the pump kept the run and its log alive"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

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

    #[tokio::test]
    async fn a_close_wakes_a_write_a_descendant_keeps_blocked() {
        // The descendant inherits the stdin read end, so killing the shell does not close the pipe:
        // a large write would hold the input lock forever without the cancellation.
        let mut child = tokio::process::Command::new("sh")
            // A background command's stdin is `/dev/null` unless it is duplicated explicitly, so
            // the descendant keeps the shell's original read end through a saved descriptor.
            .args(["-c", "exec 3<&0; sleep 5 <&3 & exit 0"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        let stdin = child.stdin.take().unwrap();
        let (run, killed) = Run::new(Some(stdin), 4096, "blocked".to_owned());
        tokio::spawn(reap(child, killed, Arc::clone(&run)));
        let session = Session::new(
            "blocked".to_owned(),
            vec!["sh".to_owned()],
            pid,
            Arc::clone(&run),
        );

        let writer = {
            let session = session.clone();
            tokio::spawn(async move { session.write(&vec![b'x'; 1 << 20]).await })
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            !writer.is_finished(),
            "the write should be parked on the full pipe"
        );

        tokio::time::timeout(Duration::from_secs(5), session.close())
            .await
            .expect("close must not wait behind a write a descendant keeps blocked")
            .unwrap();
        let error = writer.await.unwrap().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Conflict, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("stdin"), "{error:?}");
        assert!(
            error.message.contains("process has ended"),
            "the cancellation must keep the ended-input error: {error}"
        );
    }

    #[tokio::test]
    async fn a_close_stops_a_pump_a_descendant_keeps_parked_and_lets_the_run_go() {
        // The descendant inherits the stdout write end, so the pump stays parked in `read` after the
        // shell exits; closing must cancel it rather than leave the task, descriptor and log alive.
        let mut child = tokio::process::Command::new("sh")
            .args(["-c", "sleep 5 & exit 0"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (run, killed) = Run::new(None, 4096, "pumped".to_owned());
        let weak = Arc::downgrade(&run);
        tokio::spawn(pump(stdout, SessionStream::Stdout, Arc::clone(&run)));
        tokio::spawn(reap(child, killed, Arc::clone(&run)));
        let session = Session::new(
            "pumped".to_owned(),
            vec!["sh".to_owned()],
            pid,
            Arc::clone(&run),
        );

        // The shell exits at once while its descendant holds stdout open, so the shell's exit is
        // already recorded when close runs and the pump is still parked in its read.
        let exit = tokio::time::timeout(Duration::from_secs(5), session.wait())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(exit.code, Some(0), "{exit:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
        tokio::time::timeout(Duration::from_secs(5), session.close())
            .await
            .expect("close must end the handle without waiting for the pump")
            .unwrap();

        drop(session);
        drop(run);
        wait_until_run_is_dropped(weak).await;
    }

    #[tokio::test]
    async fn a_terminate_stops_a_pump_a_descendant_keeps_parked() {
        // The shell stays alive waiting on a descendant that holds stdout, so terminate takes the
        // kill path and must cancel the pump rather than leave it parked on the inherited pipe.
        let mut child = tokio::process::Command::new("sh")
            .args(["-c", "sleep 5 & wait"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (run, killed) = Run::new(None, 4096, "terminated".to_owned());
        let weak = Arc::downgrade(&run);
        tokio::spawn(pump(stdout, SessionStream::Stdout, Arc::clone(&run)));
        tokio::spawn(reap(child, killed, Arc::clone(&run)));
        let session = Session::new(
            "terminated".to_owned(),
            vec!["sh".to_owned()],
            pid,
            Arc::clone(&run),
        );

        tokio::time::sleep(Duration::from_millis(50)).await;
        tokio::time::timeout(Duration::from_secs(5), session.terminate())
            .await
            .expect("terminate must not wait for the pump")
            .unwrap();
        drop(session);
        drop(run);
        wait_until_run_is_dropped(weak).await;
    }
}
