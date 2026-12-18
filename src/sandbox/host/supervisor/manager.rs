//! One boundary's sessions: the table, its lifetime and the processes they run.

use std::collections::BTreeMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use async_trait::async_trait;
use tokio::process::Command;

use super::Spawn;
use super::process::{Run, pump, reap, spawn_error};
use super::session;
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::{
    Confine, ExecOptions, Session, SessionInfo, SessionManager, SessionSpec, SessionStream,
};
use crate::tracing::{Span, event, span};

/// One boundary's worth of processes.
///
/// Held behind an `Arc` because a handle is shared: `close` takes `&self` rather than consuming the
/// manager, so two holders may both ask for it.
pub(super) struct Manager {
    confine: Confine,
    spawn: Arc<dyn Spawn>,
    sessions: Mutex<BTreeMap<String, session::Session>>,
    closed: AtomicBool,
}

impl Manager {
    /// Built by [`Backend::open`](crate::sandbox::Backend::open) and nowhere else, so a boundary
    /// exists only after the check in `Sandbox::open` has read what this host can enforce.
    pub(super) fn new(confine: Confine, spawn: Arc<dyn Spawn>) -> Self {
        Self {
            confine,
            spawn,
            sessions: Mutex::new(BTreeMap::new()),
            closed: AtomicBool::new(false),
        }
    }

    fn lock_sessions(&self) -> Result<MutexGuard<'_, BTreeMap<String, session::Session>>> {
        self.sessions
            .lock()
            .map_err(|_| Error::internal("the session table's lock was poisoned"))
    }

    /// Refuse a session once the boundary has been released.
    ///
    /// `start` reads this twice because the flag is stored outside the table's lock: the first read
    /// refuses a manager already closed without doing any work, and the second is the one that holds,
    /// because `close` stores the flag before it takes the lock this read is holding.
    fn ensure_open(&self) -> Result<()> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(Error::new(ErrorKind::Conflict, "this manager is closed"));
        }
        Ok(())
    }
}

/// The option this supervisor would accept and never keep, if the spec asks for one.
///
/// Each answer is a field path and what sits at it: a deadline, a ceiling or input before the start is
/// a fact about a running process, and a supervisor with no clock and no OS limit can only break it by
/// starting the session anyway. It is the supervisor's refusal rather than one host's, because no host
/// built on it can keep what the supervisor cannot.
fn unkept_option(options: &ExecOptions) -> Option<(&'static str, &'static str)> {
    let resources = options.resources;
    let found = if options.timeout_millis.is_some() {
        ("options.timeout_millis", "a deadline")
    } else if options.stdin.is_some() {
        ("options.stdin", "input written before the session starts")
    } else if resources.cpu_millicores > 0 {
        ("options.resources.cpu_millicores", "a CPU ceiling")
    } else if resources.memory_bytes.is_some() {
        ("options.resources.memory_bytes", "a memory ceiling")
    } else if resources.disk_bytes.is_some() {
        ("options.resources.disk_bytes", "a disk ceiling")
    } else {
        return None;
    };
    Some(found)
}

#[async_trait]
impl SessionManager for Manager {
    /// Start one session, in this boundary's environment.
    ///
    /// The child inherits nothing: `EnvPolicy.allow` is the whole of what it sees, an empty list is an
    /// empty environment (which is what `EnvPolicy` says), and `inject` is set on top.
    ///
    /// One consequence is worth naming: a bare `argv[0]` is not looked up in the child's environment.
    /// On Unix the lookup is `execvp`'s, which reads the **calling process's** `PATH`, and the platform
    /// default (`confstr(_CS_PATH)`, normally `/bin:/usr/bin`) applies only when the caller has no
    /// `PATH` of its own. So an allow-list that runs a command by name lists `PATH`, or the argv names
    /// an absolute path: program resolution is one place where the child still depends on the host's
    /// environment, and cutting that dependency is why the allow-list exists.
    ///
    /// An allow-list entry this host does not have is absent rather than an error, because a variable
    /// that is not passed through is exactly what "not passed through" means.
    ///
    /// A per-call `timeout_millis`, `stdin` and the CPU, memory and disk ceilings are refused rather
    /// than dropped: this supervisor has no clock of its own and no OS limit, so a session started with
    /// one would run past it, and ending a process early is the caller's own `terminate`.
    ///
    /// `Resources.max_output_bytes` is the exception, because the supervisor does keep a log: the bound
    /// is the narrower of the boundary's effective ceiling and the call's request. A boundary that
    /// leaves the cap unset has the supervisor's one-mebibyte default ceiling, so a call cannot raise
    /// it past that default with a larger number.
    ///
    /// Starting is also where a boundary forgets: a session in the table that has ended is dropped
    /// here, so the manager holds the sessions that could still produce something to read rather than
    /// every session it ever ran. A handle outlives its entry and still answers `wait` and `read`.
    async fn start(&self, spec: SessionSpec) -> Result<Box<dyn Session>> {
        // The one span a session's own events hang from, created here because this is where the work
        // starts: everything after it is a process this host will not see again.
        let _session: Span = span!("session", session = crate::tracing::display(&spec.id));
        self.ensure_open()?;
        if spec.tty {
            return Err(Error::unsupported(
                "this host cannot allocate a pty: a pty is a kernel master device, not a flag on a pipe",
            )
            .at("tty"));
        }
        if let Some((field, option)) = unkept_option(&spec.options) {
            return Err(Error::unsupported(format!(
                "this host cannot keep {option}, so it refuses the session rather than run past it"
            ))
            .at(field));
        }
        let launch = self.spawn.argv(&spec, &self.confine)?;
        let Some((program, arguments)) = launch.split_first() else {
            return Err(Error::invalid("a session needs a command").at("argv"));
        };

        // Held across the spawn so an id is claimed once: two sessions under one id would leave the
        // first running in a table that can no longer reach it.
        let mut sessions = self.lock_sessions()?;
        // Read again now the table is held: a `close` between the first read and this lock has already
        // cleared the table, and a session inserted into it would run inside a released boundary.
        self.ensure_open()?;
        // Nothing else removes an entry, so without this a long-lived boundary would keep one child and
        // every byte its output ever held for every session it started; the rule is that a session is
        // forgotten once it has ended and the caller has had its chance to read the exit.
        sessions.retain(|id, session| {
            let ended = matches!(session.process().exit(), Ok(Some(_)));
            if ended {
                // A session that is forgotten is not in `list` and its output is gone, so the one place
                // it can be said that it happened is here.
                event!(
                    debug,
                    parent: &_session,
                    session = crate::tracing::display(id),
                    "sandbox.session.pruned"
                );
            }
            !ended
        });
        if sessions.contains_key(&spec.id) {
            return Err(Error::new(
                ErrorKind::Conflict,
                format!("a session named {:?} is already running", spec.id),
            )
            .at("id"));
        }

        let mut command = Command::new(program);
        command
            .args(arguments)
            .env_clear()
            .stdin(if spec.stdin {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for name in &self.confine.env.allow {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        for (name, value) in &self.confine.env.inject {
            command.env(name, value);
        }
        if let Some(work_dir) = &spec.options.work_dir {
            command.current_dir(work_dir);
        }

        let mut child = command
            .spawn()
            .map_err(|error| spawn_error(program, &error))?;
        let pid = child.id();
        let stdin = child.stdin.take();
        let Some(stdout) = child.stdout.take() else {
            return Err(
                Error::internal("a spawned process has no standard output pipe").at("argv"),
            );
        };
        let Some(stderr) = child.stderr.take() else {
            return Err(Error::internal("a spawned process has no standard error pipe").at("argv"));
        };
        let Some(pid) = pid else {
            return Err(Error::internal("a spawned process has no process id").at("argv"));
        };

        // The cap is the narrower of this boundary's ceiling and what the call asked for, with the
        // host's default standing in when the boundary declares none: a log with no cap is a log whose
        // size is decided by whatever the command prints. The same effective cap feeds every comparison
        // in `Resources`, so a huge session value cannot raise an undeclared boundary past the default.
        let cap = self
            .confine
            .resources
            .narrowed_to(&spec.options.resources)
            .effective_max_output_bytes();
        let (run, killed) = Run::new(stdin, cap, spec.id.clone());
        // Spawned rather than joined: a grandchild that inherited a pipe keeps it open after this
        // process ends, and a `close` that waited for a pump would wait for the grandchild.
        let out = Arc::clone(&run);
        tokio::spawn(pump(stdout, SessionStream::Stdout, out));
        let err = Arc::clone(&run);
        tokio::spawn(pump(stderr, SessionStream::Stderr, err));
        // The one task that holds the child, so the only one that ends or reaps it.
        tokio::spawn(reap(child, killed, Arc::clone(&run)));

        // A listing shows the command the caller asked for, never the host's wrapper: for bwrap's
        // proxy modes the wrapper carries the boundary token, which must not leak through `list`.
        let session = session::Session::new(spec.id, spec.argv, pid, run);
        sessions.insert(session.key().to_owned(), session.clone());
        // The pid is the fact `SessionInfo` carries and a log line cannot guess, and the moment a
        // session started is what lets a process on the host be joined to the session that asked for it.
        event!(
            info,
            parent: &_session,
            session = crate::tracing::display(session.key()),
            pid = crate::tracing::debug(pid),
            "sandbox.session.started"
        );
        Ok(Box::new(session))
    }

    /// Everything this boundary still holds.
    ///
    /// A session that has ended stays here until the next `start` forgets it, so an entry disappears
    /// when a session ends and another one starts; `close` empties the table instead. Removing the
    /// entry only drops the manager's handle: a `Session` handle the caller still holds keeps its
    /// process and log alive and can still read output, so what goes away is the manager's ability
    /// to list or terminate it by id, not output the caller already has a handle for.
    async fn list(&self) -> Result<Vec<SessionInfo>> {
        let sessions = self.lock_sessions()?;
        let mut listed = Vec::with_capacity(sessions.len());
        for session in sessions.values() {
            let exit = session.process().exit()?;
            let (id, argv, pid) = session.snapshot();
            listed.push(SessionInfo {
                id,
                argv,
                pid: Some(pid),
                running: exit.is_none(),
                exit,
            });
        }
        Ok(listed)
    }

    async fn terminate(&self, id: &str) -> Result<()> {
        // The process is cloned out and the table's lock released before the wait, because the wait is
        // an await and a guard held across one cannot cross a thread.
        let run = {
            let sessions = self.lock_sessions()?;
            let Some(session) = sessions.get(id) else {
                return Err(
                    Error::not_found(format!("no session named {id:?} in this boundary")).at("id"),
                );
            };
            Arc::clone(session.process())
        };
        run.terminate().await
    }

    /// Release the boundary and every session still inside it, ending each process.
    ///
    /// Every entry disappears here, whatever state its session was in: the boundary is gone, so nothing
    /// in the table can be reached again.
    async fn close(&self) -> Result<()> {
        // Stored before the table's lock, so a `start` that takes that lock afterwards reads it and
        // refuses; a `start` already holding it inserts, and the loop below ends what it inserted.
        self.closed.store(true, Ordering::SeqCst);
        // The table is emptied before anything is awaited: the boundary is gone, so nothing in it can
        // be reached again, and its lock is not held across a wait.
        let (runs, held): (Vec<Arc<Run>>, usize) = {
            let mut sessions = self.lock_sessions()?;
            let runs = sessions
                .values()
                .map(|session| Arc::clone(session.process()))
                .collect();
            let held = sessions.len();
            sessions.clear();
            (runs, held)
        };
        // A boundary that was released is the one fact `close` returns nothing about: it answers `Ok`,
        // and how many sessions it ended with it is gone from the table by then.
        event!(
            info,
            sessions = crate::tracing::debug(held),
            "sandbox.closed"
        );
        // Every session is ended even when one refuses, and the first failure is what `close`
        // reports: one stuck process is not a reason to leave the rest running.
        let mut failure: Option<Error> = None;
        for run in runs {
            if let Err(error) = run.terminate().await
                && failure.is_none()
            {
                failure = Some(error);
            }
        }
        match failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}
