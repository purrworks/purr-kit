//! The process one session runs on: its pipes, its output log and its exit.

use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, ChildStdin};
use tokio::sync::watch;
use tokio::sync::{Mutex as AsyncMutex, MutexGuard as AsyncMutexGuard, mpsc};
use tokio::time::Instant;

use super::exit::exit_of;
use super::log::{CHUNK_BYTES, Log};
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::{SessionExit, SessionOutput, SessionStream};
use crate::tracing::event;

/// How long "the process is gone and no pump is holding anything" must stay true before a reader
/// stops.
///
/// The condition alone is not enough: a pump inside `read` on a pipe the child has just closed looks
/// exactly like one parked on a pipe a grandchild holds, and the call returns zero a moment later. The
/// window is how that moment is given to it. It costs latency only in the abandoned case, and the
/// alternative — trusting the first observation — is how a clean session was reported as a lost tail
/// under load.
const TAIL_GRACE: Duration = Duration::from_millis(500);

/// What every handle on one process shares.
pub(super) struct Run {
    /// The id the caller gave this session.
    ///
    /// Kept here because the events a pump, a trim and an abandonment produce are raised by tasks that
    /// hold nothing else: without it they could report that *a* log was trimmed and not which session
    /// lost the bytes.
    session: String,
    /// The exit, once the task that owns the child has recorded one.
    ///
    /// The failure is kept as it arrived rather than folded into a message at the recording site: a
    /// wait that failed is a session whose end nobody knows, and answering `Exited` would be a guess.
    /// That failure is the only one [`Run::exit`] can return: the lock itself cannot fail it.
    exit: Mutex<Option<io::Result<SessionExit>>>,
    /// The input side, and what became of it.
    ///
    /// Async, because a write parks in the pipe and a blocking lock held across that park would stall
    /// an executor thread.
    stdin: AsyncMutex<Input>,
    /// The output read so far.
    log: Mutex<Log>,
    /// Says that something a parked caller waits on has changed: a chunk, a stream's end, the exit.
    ///
    /// A `watch` rather than a `Notify`, because a receiver remembers the version it has seen: a
    /// change that lands between a caller's look and its wait wakes the wait instead of being lost.
    changes: watch::Sender<()>,
    /// Asks the task that owns the child to end it.
    ///
    /// A channel rather than a flag, for the same reason: a request sent before that task is parked
    /// is held until it looks.
    kill: mpsc::UnboundedSender<()>,
    /// Asks the pumps to stop reading: sent when a reader abandons the tail, or when the process is
    /// ended or its handle closed while a descendant may still hold a pipe open.
    pump_stop: watch::Sender<bool>,
    /// Asks a write parked in a full pipe to release the input side, so `close` does not wait forever
    /// on a descendant that inherited the read end.
    stdin_stop: watch::Sender<bool>,
    /// How many pumps are inside a `read` right now.
    ///
    /// A pump inside the call holds nothing — the pipe is empty and it is waiting for a writer — so
    /// when every still-open stream is in that state, no bytes are in flight and a reader may stop. A
    /// timer cannot tell that apart from a task the scheduler has not reached, which is how a clean
    /// session was once reported as a lost tail on a saturated runner.
    reading: AtomicUsize,
    /// Whether a reader gave up on the tail, after which the pumps keep nothing more.
    ///
    /// Without this the field would be a claim the log keeps breaking: the pumps are not joined and the
    /// log is not trimmed, so the grandchild's next bytes would be pushed at the very sequence number
    /// the page called unreadable, and a later read would deliver them.
    abandoned: AtomicBool,
    /// Whether the one report about a trimmed log has been made.
    ///
    /// The first trim only: a chatty command crosses its cap on almost every read, and an event per
    /// crawl of the window would bury the line an operator is looking for at exactly the moment the
    /// log is unreadable.
    trim_reported: AtomicBool,
}

impl Run {
    /// One process, with both output streams still writing, and the queue its exit task reads.
    ///
    /// The receiver comes back to the caller because this type holds no `Child`: the task that does is
    /// the only one that may end the process, so the request to end it travels as a message.
    pub(super) fn new(
        stdin: Option<ChildStdin>,
        cap: u64,
        session: String,
    ) -> (Arc<Self>, mpsc::UnboundedReceiver<()>) {
        let stdin = match stdin {
            Some(pipe) => Input::Open(pipe),
            None => Input::Absent,
        };
        let (kill, killed) = mpsc::unbounded_channel();
        let pump_stop = watch::Sender::new(false);
        let stdin_stop = watch::Sender::new(false);
        let run = Arc::new(Self {
            session,
            exit: Mutex::new(None),
            stdin: AsyncMutex::new(stdin),
            log: Mutex::new(Log::new(cap)),
            changes: watch::Sender::new(()),
            kill,
            pump_stop,
            stdin_stop,
            reading: AtomicUsize::new(0),
            abandoned: AtomicBool::new(false),
            trim_reported: AtomicBool::new(false),
        });
        (run, killed)
    }

    fn lock_log(&self) -> Result<MutexGuard<'_, Log>> {
        self.log
            .lock()
            .map_err(|_| Error::internal("a session's output lock was poisoned"))
    }

    /// Whether a pump is between a `read` and a `push`, and so may still be holding bytes.
    fn bytes_in_flight(&self, log: &Log) -> bool {
        // A pump inside `read` holds nothing, and neither does one that has finished; only the state
        // in between can carry bytes this host has not been handed yet.
        self.reading.load(Ordering::SeqCst) < log.open_streams()
    }

    /// Wait for output after the cursor, or for the output to end.
    ///
    /// The wait lives here rather than in the session so the watch stays private: a caller with a
    /// receiver it can park on is a caller that can park wrong.
    pub(super) async fn wait_for_output(
        &self,
        after_seq: u64,
        max_bytes: usize,
    ) -> Result<SessionOutput> {
        // Subscribed before the first look, so a chunk pushed between the look and the wait is not a
        // chunk nobody woke for.
        let mut changes = self.changes.subscribe();
        // When the "nothing is in flight" condition was first seen, so a single observation is not
        // enough to declare a tail.
        let mut quiet_since: Option<Instant> = None;
        loop {
            let abandoned = self.abandoned.load(Ordering::SeqCst);
            let (page, in_flight) = {
                let mut log = self.lock_log()?;
                (
                    log.page(after_seq, max_bytes, abandoned),
                    self.bytes_in_flight(&log),
                )
            };
            // Output the pumps have taken is handed over even when the process is gone: a child that
            // exits after writing leaves its last bytes in the pipe, and dropping them would make the
            // tail loss cover something that was actually read.
            if !page.chunks.is_empty() {
                return Ok(page);
            }
            if page.eof {
                return Ok(page);
            }
            if self.exit()?.is_some() && !in_flight {
                // The runtime's clock, so the deadline below and this measurement cannot disagree.
                let since = *quiet_since.get_or_insert_with(Instant::now);
                if since.elapsed() >= TAIL_GRACE {
                    // The process is gone and, for a whole window, no pump has been holding anything:
                    // whatever the pipes still hold is held by someone else, so stopping here cannot
                    // truncate output this host took.
                    //
                    // A warning rather than a debug line: a lost tail is output the caller asked for and
                    // did not get, and `tail_lost` on the page says a sequence number without saying why
                    // or how long the host waited for a pipe that was already empty.
                    event!(
                        warn,
                        session = crate::tracing::display(&self.session),
                        after_seq = after_seq,
                        quiet_millis =
                            u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX),
                        "sandbox.tail.abandoned"
                    );
                    self.abandon();
                    return Ok(SessionOutput {
                        next_seq: after_seq,
                        chunks: Vec::new(),
                        eof: true,
                        dropped_before: None,
                        tail_lost: Some(after_seq),
                    });
                }
                // Woken at the deadline, not only by a pump: the notifier is a pump, and a pump ends
                // only when its pipe closes. A process that exits while a grandchild holds the pipes
                // notifies nothing, so the wait has to come back and look at the clock.
                let left = TAIL_GRACE.saturating_sub(since.elapsed());
                let _ = tokio::time::timeout(left, changes.changed()).await;
            } else {
                quiet_since = None;
                let _ = changes.changed().await;
            }
        }
    }

    /// The input side, for the handle that writes to it.
    pub(super) async fn lock_stdin(&self) -> AsyncMutexGuard<'_, Input> {
        self.stdin.lock().await
    }

    /// The input side, if no write is holding it.
    ///
    /// `close_input` asks this way rather than waiting: a write to a child that is not reading parks on
    /// a full pipe while it holds this lock, so a close that queued behind it would be unavailable in
    /// exactly the case it exists for.
    pub(super) fn try_lock_stdin(&self) -> Option<AsyncMutexGuard<'_, Input>> {
        self.stdin.try_lock().ok()
    }

    /// Ask a write parked in a full pipe to give the input side back.
    pub(super) fn cancel_stdin(&self) {
        // `send_replace` stores the value even with no receiver yet, so a write that subscribes after
        // `close` started still sees the cancellation instead of parking forever.
        let _ = self.stdin_stop.send_replace(true);
    }

    /// A receiver that wakes when writes to the input must stop.
    pub(super) fn stdin_cancelled(&self) -> watch::Receiver<bool> {
        self.stdin_stop.subscribe()
    }

    /// Ask the pumps to stop, waking one parked in a pipe read.
    fn stop_pumps(&self) {
        // `send_replace` stores the value even with no receiver yet, so a pump scheduled after the
        // session ended still sees the cancellation at its first look.
        let _ = self.pump_stop.send_replace(true);
    }

    /// A receiver that wakes when the pumps are told to stop.
    fn pumps_cancelled(&self) -> watch::Receiver<bool> {
        self.pump_stop.subscribe()
    }

    /// Record that a cancelled pump could not reach end of file.
    ///
    /// The bytes already read are kept, but a descendant may still hold the write end, so the log
    /// must report a possibly lost tail rather than a clean end of output.
    fn mark_truncated(&self) {
        if let Ok(mut log) = self.log.lock() {
            log.mark_truncated();
        }
        let _ = self.changes.send(());
    }

    /// Stop keeping what the pipes deliver, and tell a reader parked on the log.
    fn abandon(&self) {
        self.abandoned.store(true, Ordering::SeqCst);
        self.stop_pumps();
        let _ = self.changes.send(());
    }

    /// Whether a reader has given up on the tail.
    ///
    /// A pump asks this so it can stop rather than drain a pipe nobody will read: keeping the read end
    /// open would consume whatever the writer produces and throw it away, at the writer's rate and with
    /// no backpressure to slow it, for as long as the writer runs.
    pub(super) fn abandoned(&self) -> bool {
        self.abandoned.load(Ordering::SeqCst)
    }

    /// Add what one read took off a pipe, at the next sequence number.
    fn push(&self, stream: SessionStream, bytes: &[u8]) {
        if let Ok(mut log) = self.log.lock() {
            if self.abandoned.load(Ordering::SeqCst) {
                // The reader has said it will not look again, so keeping this would make the coordinate
                // it was given a lie.
                return;
            }
            if let Some((dropped, held, cap)) = log.push(stream, bytes)
                && !self.trim_reported.swap(true, Ordering::SeqCst)
            {
                // What a caller sees is `dropped_before`, a sequence number, and only when it asked
                // from behind the window. That the cap was reached at all is a fact about the session
                // rather than about one page, and this is the one place it is recorded.
                event!(
                    debug,
                    session = crate::tracing::display(&self.session),
                    dropped = dropped,
                    held = held,
                    cap = cap,
                    "sandbox.log.trimmed"
                );
            }
        }
        let _ = self.changes.send(());
    }

    /// Say that one stream has ended.
    fn end_stream(&self) {
        if let Ok(mut log) = self.log.lock() {
            log.end_stream();
        }
        let _ = self.changes.send(());
    }

    /// The exit, once the task that owns the child has recorded one; `None` while it runs.
    pub(super) fn exit(&self) -> Result<Option<SessionExit>> {
        // A poisoned lock is not a fact about the exit: `SessionExit` is a plain value and a panic that
        // left the lock poisoned cannot have left it half-written. Failing here instead would make one
        // task's panic answer every later `list` and `read` with `internal`, for the life of the
        // boundary, which is a worse outcome than reading the value that is there.
        let exit = self.exit.lock().unwrap_or_else(PoisonError::into_inner);
        match exit.as_ref() {
            Some(Ok(exit)) => Ok(Some(*exit)),
            Some(Err(error)) => Err(Error::internal(format!(
                "waiting for a session failed: {error}"
            ))),
            None => Ok(None),
        }
    }

    /// Keep the one answer the child's exit produced, for every handle that asks for it later.
    ///
    /// A poisoned lock is not a fact about the exit, so the value is written through the poison
    /// rather than dropped: losing it would make every later `wait` park forever on a task that
    /// already ended.
    fn record(&self, outcome: io::Result<SessionExit>) {
        *self.exit.lock().unwrap_or_else(PoisonError::into_inner) = Some(outcome);
        let _ = self.changes.send(());
    }

    /// Wait for the exit, without asking the child: the recorded answer is what a `wait` returns.
    pub(super) async fn wait_for_exit(&self) -> Result<SessionExit> {
        // Subscribed before the first look, for the reason the output wait does it.
        let mut changes = self.changes.subscribe();
        loop {
            if let Some(exit) = self.exit()? {
                return Ok(exit);
            }
            let _ = changes.changed().await;
        }
    }

    /// End the process, if it is still running, and reap it.
    ///
    /// The request goes to the task that owns the child rather than to the child, and the exit is
    /// awaited here, so a caller that ended a session knows it was reaped and no zombie is left for
    /// the life of the application. `SIGKILL` cannot be caught, so the reap is the wait's next step
    /// rather than a park.
    pub(super) async fn terminate(&self) -> Result<()> {
        // Ending the session must release a write parked behind a descendant that inherited the
        // input's read end, as well as the pumps a descendant can keep parked on the output pipes.
        self.cancel_stdin();
        match self.exit() {
            Ok(Some(_)) => {
                // Already gone, but a descendant may still hold a pipe open: stopping the pumps here
                // is what releases the read ends and the log a close would otherwise leave behind.
                self.stop_pumps();
                return Ok(());
            }
            Ok(None) => {}
            Err(error) => {
                // A recorded wait failure is still a session that is over: no pump may keep a pipe
                // and the log alive behind it.
                self.stop_pumps();
                return Err(error);
            }
        }
        // A send that fails means the task has already finished, and the exit it recorded is what the
        // wait below answers.
        let _ = self.kill.send(());
        let exit = self.wait_for_exit().await;
        // Whether the child ended or the wait failed, the session is over: any pump still parked on a
        // pipe a descendant inherited must stop rather than hold the descriptor and the log for its
        // life.
        self.stop_pumps();
        exit.map(|_| ())
    }
}

/// The input side of one process, and what became of it.
///
/// The states are kept apart because they mean different things to a caller: a spec that asked for no
/// input side has nowhere to write, while a session whose input was closed after being asked for is a
/// conflict rather than a feature that never existed.
pub(super) enum Input {
    /// The spec asked for no input side.
    Absent,
    /// The pipe, while it is open.
    Open(ChildStdin),
    /// A pipe that was closed after a caller asked for one.
    Closed,
}

impl Input {
    /// Drop the write end of the pipe, which is what the child reads as the end of its input.
    ///
    /// One transition for the two callers that close the input: `close_input` answers when a write
    /// holds the handle and `close` waits for it after ending the process, but what "closed" means is
    /// the same either way.
    pub(super) fn close(&mut self) {
        if let Input::Open(_) = *self {
            *self = Input::Closed;
        }
    }
}

/// Wait for the one process, or end it when the session asks.
///
/// One task owns the child for the session's life, because `wait` and `start_kill` both need
/// `&mut Child`. That is also why a `terminate` cannot park behind a `wait`: the signal is a message
/// to this task, and this task is not the one waiting inside a lock.
pub(super) async fn reap(mut child: Child, mut kill: mpsc::UnboundedReceiver<()>, run: Arc<Run>) {
    let (status, terminated) = tokio::select! {
        waited = child.wait() => (waited, false),
        Some(()) = kill.recv() => {
            // `start_kill` rather than `kill`: the `wait` below is then the only place the process is
            // reaped, and the status it answers is the one `exit_of` is given.
            let _ = child.start_kill();
            (child.wait().await, true)
        }
    };
    let exit = status.map(|status| exit_of(status, terminated));
    if let Ok(exit) = &exit {
        // The code, the signal and the reason a session ended are returned by `wait`, and are recorded
        // here because this is the one task that owns the child: a caller that never waited, or that is
        // gone by the time the process ends, leaves no other trace of how it ended.
        event!(
            info,
            session = crate::tracing::display(&run.session),
            code = crate::tracing::debug(exit.code),
            signal = crate::tracing::debug(exit.signal),
            reason = crate::tracing::debug(exit.reason),
            "sandbox.session.ended"
        );
    }
    run.record(exit);
}

/// Read what is already available after a pump was asked to stop, giving the pipe a bounded
/// chance to report readiness and EOF.
///
/// Answers the reason to record for the pump's stop event, and whether the pipe was still open
/// when the drain finished: the kernel may hold bytes a cancelled pump has not taken yet, and a
/// descendant may still hold the write end so a clean end of output cannot be claimed. A read may
/// first return pending while the runtime delivers readiness for data or EOF that is already in
/// the kernel, so the drain waits up to [`TAIL_GRACE`] before deciding the tail is open.
async fn drain_cancelled(
    pipe: &mut (impl AsyncRead + Unpin),
    buffer: &mut [u8],
    stream: SessionStream,
    run: &Run,
    carry: &mut Vec<u8>,
) -> (&'static str, bool) {
    loop {
        if run.abandoned() {
            return ("abandoned", false);
        }
        let read = match tokio::time::timeout(TAIL_GRACE, pipe.read(&mut *buffer)).await {
            Ok(read) => read,
            // Nothing became readable within the grace: a descendant may still hold the write
            // end, so the tail is possibly truncated.
            Err(_) => return ("cancelled", true),
        };
        match read {
            Ok(0) => return ("cancelled", false),
            Ok(read) => {
                carry.extend_from_slice(&buffer[..read]);
                let cut = boundary(carry);
                if cut > 0 {
                    run.push(stream, &carry[..cut]);
                    carry.drain(..cut);
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return ("read failed", true),
        }
    }
}

/// Read one pipe to its end, cutting what arrives into chunks.
pub(super) async fn pump(mut pipe: impl AsyncRead + Unpin, stream: SessionStream, run: Arc<Run>) {
    let mut buffer = vec![0u8; CHUNK_BYTES];
    let mut carry: Vec<u8> = Vec::new();
    let mut stopped = run.pumps_cancelled();
    let mut reason = "eof";
    let mut cancelled = false;
    loop {
        if run.abandoned() {
            // The reader has stopped, so this pipe has no consumer. Dropping it — which `break` does —
            // closes the read end, and the writer learns what a writer behind `head` learns: nobody is
            // listening. Reading on instead would drain a pipe into a discard, at whatever rate the
            // writer writes.
            reason = "abandoned";
            break;
        }
        if cancelled || *stopped.borrow_and_update() {
            // Cancellation happens after the process was ended or reaped, so whatever is already in
            // the kernel pipe belongs to output the caller asked for. Drain it without waiting for
            // a descendant that may still hold the write end, and mark a pipe that never reached
            // EOF so the page reports the loss instead of a clean end.
            let (drained_reason, truncated) =
                drain_cancelled(&mut pipe, &mut buffer, stream, &run, &mut carry).await;
            reason = drained_reason;
            if truncated {
                run.mark_truncated();
            }
            break;
        }
        run.reading.fetch_add(1, Ordering::SeqCst);
        let read = tokio::select! {
            biased;
            _ = stopped.changed() => {
                run.reading.fetch_sub(1, Ordering::SeqCst);
                cancelled = true;
                continue;
            }
            read = pipe.read(&mut buffer) => read,
        };
        run.reading.fetch_sub(1, Ordering::SeqCst);
        match read {
            Ok(0) => break,
            Ok(read) => {
                carry.extend_from_slice(&buffer[..read]);
                let cut = boundary(&carry);
                if cut > 0 {
                    // Handed over as the bytes that were read, so a read the log joins into the chunk
                    // already holding its run costs a copy and not an allocation.
                    run.push(stream, &carry[..cut]);
                    carry.drain(..cut);
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => {
                reason = "read failed";
                break;
            }
        }
    }
    // Whatever a stream ended in the middle of is emitted rather than kept: there is no next read to
    // finish it.
    if !carry.is_empty() {
        run.push(stream, &carry);
    }
    run.end_stream();
    // Which of the three ways a pump stops is the fact the log cannot carry: a stream that ended because
    // the child closed it, one that ended because a reader gave up, and one that ended because the pipe
    // failed all read the same from a page.
    event!(
        debug,
        session = crate::tracing::display(&run.session),
        stream = crate::tracing::debug(stream),
        reason = reason,
        "sandbox.pump.stopped"
    );
}

/// Where these bytes can be cut without splitting a character.
///
/// A chunk's bytes end on a UTF-8 boundary, so a caller decoding one chunk never has to wait for the
/// next. A sequence a pipe read cut in half waits for the rest of itself; bytes that are not UTF-8 at
/// all are output too, so they are cut where decoding stopped understanding them.
pub(in crate::sandbox::host) fn boundary(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(error) => match error.error_len() {
            Some(length) => error.valid_up_to() + length,
            None => error.valid_up_to(),
        },
    }
}

/// Why a process could not be started, said in terms of the argv that asked for it.
pub(super) fn spawn_error(program: &str, error: &io::Error) -> Error {
    let message = format!("{program}: {error}");
    match error.kind() {
        io::ErrorKind::NotFound => Error::not_found(message).at("argv"),
        io::ErrorKind::PermissionDenied => Error::denied(message).at("argv"),
        _ => Error::internal(message).at("argv"),
    }
}

/// Why writing to a session failed.
///
/// A broken pipe is not a bug in this crate: the process on the other end has ended, and that is a
/// state the caller can act on.
pub(super) fn input_error(error: io::Error) -> Error {
    if error.kind() == io::ErrorKind::BrokenPipe {
        Error::new(
            ErrorKind::Conflict,
            "the session's input is closed: the process has ended",
        )
        .at("stdin")
    } else {
        Error::internal(format!("writing to a session's input failed: {error}")).at("stdin")
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]
    #![expect(
        clippy::expect_used,
        reason = "a deadline that expires is the failure the test is looking for, so it is a panic too"
    )]

    use super::*;
    use crate::sandbox::ExitReason;

    /// Wait until a pump is parked inside its pipe read, so cancellation is tested against that
    /// state rather than against a loop that has not reached it yet.
    async fn wait_until_parked(run: &Run) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while run.reading.load(Ordering::SeqCst) == 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the pump never parked in its read"
            );
            tokio::task::yield_now().await;
        }
    }

    #[tokio::test]
    async fn an_abandoned_pump_wakes_from_a_parked_read_and_releases_its_run() {
        let (run, _killed) = Run::new(None, 4096, "abandoned".to_owned());
        let (_writer, reader) = tokio::io::duplex(64);
        let task = tokio::spawn(pump(reader, SessionStream::Stdout, Arc::clone(&run)));
        wait_until_parked(&run).await;

        run.abandon();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .expect("an abandoned pump must wake from its read")
            .unwrap();
        assert_eq!(
            Arc::strong_count(&run),
            1,
            "the pump released the run and its log"
        );
    }

    #[tokio::test]
    async fn a_cancelled_pump_wakes_from_a_parked_read_and_releases_its_run() {
        let (run, _killed) = Run::new(None, 4096, "cancelled".to_owned());
        let (_writer, reader) = tokio::io::duplex(64);
        let task = tokio::spawn(pump(reader, SessionStream::Stdout, Arc::clone(&run)));
        wait_until_parked(&run).await;

        run.stop_pumps();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .expect("a cancelled pump must wake from its read")
            .unwrap();
        assert_eq!(
            Arc::strong_count(&run),
            1,
            "the pump released the run and its log"
        );
    }

    #[test]
    fn an_exit_survives_the_lock_that_records_it_being_poisoned() {
        // A panic in one task leaves the lock poisoned for the life of the process. `SessionExit` is a
        // plain value, so the poison says nothing about it: failing the read instead would make one
        // task's panic turn every later `list` and `read` on this boundary into `internal`.
        let (run, _killed) = Run::new(None, 1024, "poisoned".to_owned());
        run.record(Ok(SessionExit {
            code: Some(0),
            signal: None,
            reason: ExitReason::Exited,
        }));

        // The panic that poisons it, with its hook silenced so a passing test does not print one.
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Ok(_held) = run.exit.lock() {
                panic!("a panic while the lock is held is what poisons it");
            }
        }));
        std::panic::set_hook(hook);
        assert!(poisoned.is_err(), "the lock should be poisoned");

        let exit = run.exit().ok().flatten().and_then(|exit| exit.code);
        assert_eq!(exit, Some(0), "a poisoned lock must not hide an exit");

        // And a record that arrives after the poison must still be kept, or the wait that asks for
        // it would park forever.
        run.record(Ok(SessionExit {
            code: Some(9),
            signal: None,
            reason: ExitReason::Exited,
        }));
        let exit = run.exit().ok().flatten().and_then(|exit| exit.code);
        assert_eq!(
            exit,
            Some(9),
            "a poisoned lock must not drop a recorded exit"
        );
    }

    #[tokio::test]
    async fn a_cancelled_pump_drains_bytes_already_in_the_pipe_and_marks_the_open_tail() {
        let (run, _killed) = Run::new(None, 4096, "drain".to_owned());
        let (mut writer, reader) = tokio::io::duplex(64);
        tokio::io::AsyncWriteExt::write_all(&mut writer, b"kept")
            .await
            .unwrap();
        // Keep `writer` alive so the pipe never reaches EOF, and cancel before the pump runs: the
        // bytes are already readable and must not be discarded with the cancellation.
        let (empty_writer, empty_reader) = tokio::io::duplex(64);
        drop(empty_writer);
        run.stop_pumps();
        let stdout = tokio::spawn(pump(reader, SessionStream::Stdout, Arc::clone(&run)));
        let stderr = tokio::spawn(pump(empty_reader, SessionStream::Stderr, Arc::clone(&run)));
        stdout.await.unwrap();
        stderr.await.unwrap();

        let page = run.wait_for_output(0, 4096).await.unwrap();
        assert_eq!(page.chunks.len(), 1, "{page:?}");
        assert_eq!(page.chunks[0].bytes, b"kept".to_vec());
        assert!(page.eof, "{page:?}");
        assert_eq!(
            page.tail_lost,
            Some(1),
            "a pipe a writer still holds cannot report a clean end: {page:?}"
        );
        let after = run.wait_for_output(1, 4096).await.unwrap();
        assert!(after.chunks.is_empty(), "{after:?}");
        assert_eq!(after.tail_lost, Some(1), "{after:?}");
    }

    #[tokio::test]
    async fn a_cancelled_pump_that_reaches_eof_is_not_marked_truncated() {
        let (run, _killed) = Run::new(None, 4096, "eof".to_owned());
        let (mut writer, reader) = tokio::io::duplex(64);
        tokio::io::AsyncWriteExt::write_all(&mut writer, b"done")
            .await
            .unwrap();
        drop(writer);
        let (empty, empty_reader) = tokio::io::duplex(64);
        drop(empty);
        run.stop_pumps();
        let stdout = tokio::spawn(pump(reader, SessionStream::Stdout, Arc::clone(&run)));
        let stderr = tokio::spawn(pump(empty_reader, SessionStream::Stderr, Arc::clone(&run)));
        stdout.await.unwrap();
        stderr.await.unwrap();

        let page = run.wait_for_output(0, 4096).await.unwrap();
        assert_eq!(page.chunks.len(), 1, "{page:?}");
        assert_eq!(page.chunks[0].bytes, b"done".to_vec());
        assert!(page.eof, "{page:?}");
        assert_eq!(
            page.tail_lost, None,
            "a pipe already at EOF has no tail to lose: {page:?}"
        );
    }

    #[tokio::test]
    async fn a_terminate_that_finds_a_failed_exit_still_stops_the_pumps() {
        let (run, _killed) = Run::new(None, 4096, "failed".to_owned());
        let (_writer, reader) = tokio::io::duplex(64);
        let task = tokio::spawn(pump(reader, SessionStream::Stdout, Arc::clone(&run)));
        wait_until_parked(&run).await;
        run.record(Err(io::Error::other("the wait failed")));

        let error = run.terminate().await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal, "{error:?}");
        assert!(
            error.message.contains("waiting for a session failed"),
            "{error:?}"
        );
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .expect("a failed terminate must still stop the pump")
            .unwrap();
        assert_eq!(
            Arc::strong_count(&run),
            1,
            "the pump released the run and its log"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_close_that_cannot_end_the_process_still_closes_the_input() {
        use std::process::Stdio;

        use super::super::session::Session as Handle;
        use crate::sandbox::Session as _;

        let mut child = tokio::process::Command::new("sleep")
            .arg("30")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        let stdin = child.stdin.take().unwrap();
        let (run, _killed) = Run::new(Some(stdin), 4096, "failed-close".to_owned());
        let session = Handle::new(
            "failed-close".to_owned(),
            vec!["sleep".to_owned()],
            pid,
            Arc::clone(&run),
        );
        run.record(Err(io::Error::other("the wait failed")));

        let error = session.close().await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal, "{error:?}");
        assert!(
            error.message.contains("waiting for a session failed"),
            "{error:?}"
        );
        assert!(
            matches!(*run.lock_stdin().await, Input::Closed),
            "a close that could not end the process must still release its input"
        );
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}
