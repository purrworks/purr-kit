use serde::{Deserialize, Serialize};

/// The output cap a host keeps when neither a boundary nor a call declares one.
///
/// `Resources::max_output_bytes = None` means this ceiling, never unbounded; the supervisor's log
/// applies the same value so the configuration and the kept output agree.
pub(crate) const DEFAULT_MAX_OUTPUT_BYTES: u64 = 1024 * 1024;

/// How a command may be run.
///
/// The ceiling, not the request: a call may ask for a shorter timeout through
/// `ExecOptions`, never a longer one. `shell` names the shell a command tool
/// should use; empty means the backend's own.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExecPolicy {
    /// Ceiling for one command, in milliseconds. Absent means the backend's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_millis: Option<u64>,
    /// The shell a command tool should use.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shell: Option<String>,
}

impl ExecPolicy {
    /// Whether `next` permits no more than `self` does.
    ///
    /// A shorter timeout narrows; naming a different shell does not narrow or
    /// widen, it changes the program, so it is only allowed to stay the same or
    /// be left to the backend.
    #[must_use]
    pub fn narrows_to(&self, next: &Self) -> bool {
        let shortens = match (self.timeout_millis, next.timeout_millis) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(ceiling), Some(asked)) => tighter(Some(ceiling), Some(asked)) == Some(asked),
        };
        let same_shell = next.shell.is_none() || next.shell == self.shell;
        shortens && same_shell
    }
}

/// A confinement's ceiling for one call, lowered by what the call asked for.
///
/// A manager's helper rather than a caller's: the manager is the only party that holds both the
/// boundary's ceiling and the call's request, and resolving it anywhere a caller can reach would let
/// a call raise its own limit. Private for that reason.
///
/// `None` on the call means "whatever the ceiling allows", which is not the same as "no limit": the
/// distinction is the one the whole budget model rests on.
fn tighter(ceiling: Option<u64>, asked: Option<u64>) -> Option<u64> {
    match (ceiling, asked) {
        (Some(ceiling), Some(asked)) => Some(ceiling.min(asked)),
        (Some(ceiling), None) => Some(ceiling),
        (None, asked) => asked,
    }
}

/// Caps on what one command may consume.
///
/// Zero means unbounded here; a backend that cannot enforce a non-zero value must
/// refuse the session rather than ignore it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Resources {
    /// CPU share, in thousandths of a core.
    #[serde(default)]
    pub cpu_millicores: u32,
    /// Memory ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_bytes: Option<u64>,
    /// Disk ceiling. No local backend reports this today.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disk_bytes: Option<u64>,
    /// Cap on the output one session keeps, both streams together.
    ///
    /// `None` means the host's default output cap — one mebibyte — rather than unbounded, so a call
    /// cannot raise the ceiling by naming a larger number; the cap in force is the smaller of the
    /// effective boundary ceiling and the call's request. `Some(0)` asks for no history: every older
    /// chunk is dropped, though the newest chunk is still kept because a page has to carry the output
    /// that arrived. A zero here is a measurement rather than the absence of one, unlike the ceilings
    /// above, because the type already says which is which.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_bytes: Option<u64>,
}

impl Resources {
    /// The output cap in force when no explicit one is declared: the host's default.
    pub(crate) fn effective_max_output_bytes(&self) -> u64 {
        self.max_output_bytes.unwrap_or(DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// The effective caps for one call: the ceiling, lowered by what the call
    /// asked for. A call may ask for **less**; asking for more gets the ceiling.
    ///
    /// The returned `max_output_bytes` is always explicit: an undeclared ceiling is the host's
    /// default output cap, and an undeclared call inherits the effective ceiling rather than asking
    /// for no limit.
    #[must_use]
    pub fn narrowed_to(&self, call: &Self) -> Self {
        let output_ceiling = self.effective_max_output_bytes();
        let output_asked = call.max_output_bytes.unwrap_or(output_ceiling);
        Self {
            cpu_millicores: if call.cpu_millicores == 0 {
                self.cpu_millicores
            } else if self.cpu_millicores == 0 {
                call.cpu_millicores
            } else {
                self.cpu_millicores.min(call.cpu_millicores)
            },
            memory_bytes: lower(self.memory_bytes, call.memory_bytes),
            disk_bytes: lower(self.disk_bytes, call.disk_bytes),
            max_output_bytes: Some(output_ceiling.min(output_asked)),
        }
    }

    /// Whether `next` asks for no more than `self` on every cap.
    ///
    /// `None` for `max_output_bytes` is the host default rather than unbounded, so a boundary that
    /// leaves it unset cannot be widened by a session naming an enormous value; the other ceilings
    /// keep their absence-is-unbounded meaning.
    pub(super) fn narrows_to(&self, next: &Self) -> bool {
        let cpu_narrows = match (self.cpu_millicores, next.cpu_millicores) {
            (0, _) => true,
            (_, 0) => false,
            (ceiling, asked) => asked <= ceiling,
        };
        let lower_narrows = |ceiling: Option<u64>, asked: Option<u64>| match (ceiling, asked) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(ceiling), Some(asked)) => asked <= ceiling,
        };
        cpu_narrows
            && lower_narrows(self.memory_bytes, next.memory_bytes)
            && lower_narrows(self.disk_bytes, next.disk_bytes)
            && next.effective_max_output_bytes() <= self.effective_max_output_bytes()
    }
}

fn lower(ceiling: Option<u64>, asked: Option<u64>) -> Option<u64> {
    match (ceiling, asked) {
        (None, asked) => asked,
        (ceiling, None) => ceiling,
        (Some(ceiling), Some(asked)) => Some(ceiling.min(asked)),
    }
}

// ---------------------------------------------------------------------------
// Confine
// ---------------------------------------------------------------------------

/// What one command asks for.
///
/// The working directory is here and not in [`crate::sandbox::Confine`] because it is a per-call
/// argument: a session has no single directory, and a default would silently
/// become the daemon's own.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExecOptions {
    /// Where it runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work_dir: Option<String>,
    /// Bytes written to its stdin before it runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stdin: Option<Vec<u8>>,
    /// Ceiling for this command, never above the confine's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_millis: Option<u64>,
    /// The caps this call asks for; they may only lower the ceiling.
    #[serde(default)]
    pub resources: Resources,
}

/// One session to start.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SessionSpec {
    /// Caller-chosen id.
    pub id: String,
    /// The command line. No shell: an argv cannot be word-split by accident.
    pub argv: Vec<String>,
    /// Whether to allocate a pty.
    #[serde(default)]
    pub tty: bool,
    /// Rows, for a pty.
    #[serde(default)]
    pub rows: u16,
    /// Columns, for a pty.
    #[serde(default)]
    pub cols: u16,
    /// Whether an input side is wanted.
    #[serde(default)]
    pub stdin: bool,
    /// Per-command options.
    #[serde(default)]
    pub options: ExecOptions,
}
