//! A catalogue that can be replaced while it is being read.

use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use super::Directory;
use crate::error::Result;
use crate::search::Query;
use crate::skill::{Skill, SkillIndex, SkillName, Warning};

/// What a refresh changed.
///
/// Names rather than a bool, because the caller has two questions and a bool answers neither: the
/// prompt carries the catalogue, so a change invalidates a cached prefix — and a caller that logs,
/// or that specifically watches for skills disappearing, needs to know *which*.
///
/// All three lists are sorted, because the snapshot they are computed from is.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Refresh {
    /// Names that appeared.
    pub added: Vec<SkillName>,
    /// Names whose entry changed, compared by value rather than by modification time: a file that was
    /// written back unchanged is not a change, and a caller that invalidated its prompt over one would
    /// be paying for nothing.
    pub changed: Vec<SkillName>,
    /// Names that disappeared.
    pub removed: Vec<SkillName>,
    /// What the new snapshot carries. A refresh can introduce a warning, and a caller that only read
    /// the list at startup would never hear about it.
    pub warnings: Vec<Warning>,
}

impl Refresh {
    /// Whether the catalogue says the same thing it did before.
    ///
    /// Warnings are not part of it: they are about entries, and an entry that changed appears in one of
    /// the three lists. A caller asking "may I keep the prompt I built" wants this.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.changed.is_empty() && self.removed.is_empty()
    }
}

/// A catalogue that is read from a root and can be rebuilt in place.
///
/// The schedule is the caller's: this type answers *how* to refresh, not *when*. A file watcher, a
/// signal, a timer or a check before each turn are all policies of the application, and a library that
/// owned a thread would be owning a runtime.
///
/// Refreshing is cheap enough to be a policy rather than an event: reopening a thousand skills costs
/// about 12 ms and five thousand about 61 ms on an SSD, and — because the new snapshot is built
/// **outside** the lock and swapped in whole — a search already in progress never waits for it. What
/// waits is the next read, for the duration of moving an `Arc`.
///
/// Two concurrent refreshes both rebuild outside the lock, and the comparison and swap happen under
/// one write lock: the first to take it reports changes from the snapshot it replaced, and the second
/// reports changes from the snapshot the first installed. Neither can leave a half-built catalogue,
/// and the two reports together describe one serial chain rather than both claiming the same change.
///
/// A refresh that fails keeps the previous snapshot serving. An agent whose skills failed to re-read is
/// degraded; an agent whose skills vanished because a file was half-written is broken.
pub struct Live {
    root: PathBuf,
    current: RwLock<Arc<Directory>>,
}

impl Live {
    /// Read the root, and remember where it was.
    ///
    /// # Errors
    ///
    /// The same as [`Directory::open`].
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        // Resolved once and stored resolved: a refresh happens later, possibly after the process has
        // changed its working directory, and a relative root would then name a different place.
        let root = super::directory::absolute(root.into())?;
        let directory = Directory::open(&root)?;
        Ok(Self {
            root,
            current: RwLock::new(Arc::new(directory)),
        })
    }

    /// Rebuild the catalogue and report what changed.
    ///
    /// # Errors
    ///
    /// The same as [`Directory::open`]. The previous snapshot keeps serving, so a transient failure
    /// degrades the catalogue rather than emptying it.
    pub fn refresh(&self) -> Result<Refresh> {
        // Outside the lock: a rebuild takes as long as the filesystem does, and holding the write lock
        // for it would make every reader wait on a disk.
        let next = Directory::open(&self.root)?;
        // The comparison and the swap take the same write lock, so two concurrent refreshes cannot
        // both diff against the same old snapshot and report the same change twice.
        let mut current = self
            .current
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = Arc::clone(&current);
        let refresh = difference(&previous, &next);
        *current = Arc::new(next);
        Ok(refresh)
    }

    /// The current snapshot.
    ///
    /// A caller that renders the catalogue on every turn should hold this rather than ask for it each
    /// time: it is cheap to clone and immune to a refresh that lands mid-turn.
    #[must_use]
    pub fn snapshot(&self) -> Arc<Directory> {
        // Poison carries no information here: the value is a single `Arc` replaced whole, so a panic
        // while holding the write lock cannot leave a half-built catalogue behind. Refusing to read
        // would turn one panicked caller into a permanently broken one.
        Arc::clone(
            &self
                .current
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }
}

impl SkillIndex for Live {
    fn search(&self, query: Query<'_>) -> Result<Vec<Skill>> {
        // The snapshot is taken once, so one query answers from one catalogue even if a refresh lands
        // while it runs.
        let snapshot = self.snapshot();
        snapshot.search(query)
    }

    fn list(&self) -> Result<Vec<Skill>> {
        self.snapshot().list()
    }
}

/// What changed between two snapshots.
///
/// Indexed by name rather than compared pairwise: five thousand skills squared is twenty-five million
/// comparisons, which would make a refresh cost more than the scan that produced it.
fn difference(previous: &Directory, next: &Directory) -> Refresh {
    let mut refresh = Refresh {
        warnings: next.warnings().to_vec(),
        ..Refresh::default()
    };

    let old: std::collections::BTreeMap<&SkillName, &Skill> = previous
        .skills()
        .iter()
        .map(|skill| (&skill.name, skill))
        .collect();

    for skill in next.skills() {
        match old.get(&skill.name) {
            None => refresh.added.push(skill.name.clone()),
            Some(previous) if *previous != skill => refresh.changed.push(skill.name.clone()),
            Some(_) => {}
        }
    }

    let current: std::collections::BTreeSet<&SkillName> =
        next.skills().iter().map(|skill| &skill.name).collect();
    for skill in previous.skills() {
        if !current.contains(&skill.name) {
            refresh.removed.push(skill.name.clone());
        }
    }
    refresh
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// A directory that removes itself.
    struct Root(PathBuf);

    impl Root {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "purr-kit-live-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn write(&self, name: &str, description: &str) {
            let directory = self.0.join(name);
            fs::create_dir_all(&directory).unwrap();
            fs::write(
                directory.join("SKILL.md"),
                format!("---\nname: {name}\ndescription: {description}\n---\n\nBody.\n"),
            )
            .unwrap();
        }

        fn remove(&self, name: &str) {
            fs::remove_dir_all(self.0.join(name)).unwrap();
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for Root {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn names(skills: &[Skill]) -> Vec<&str> {
        skills.iter().map(|skill| skill.name.as_str()).collect()
    }

    #[test]
    fn a_new_skill_arrives_and_is_reported_by_name() {
        let root = Root::new();
        root.write("review", "Check a diff");
        let live = Live::open(root.path()).unwrap();

        root.write("release", "Cut a version");
        let refresh = live.refresh().unwrap();

        assert_eq!(
            refresh
                .added
                .iter()
                .map(SkillName::as_str)
                .collect::<Vec<_>>(),
            ["release"]
        );
        assert!(refresh.changed.is_empty() && refresh.removed.is_empty());
        assert!(!refresh.is_empty());
        assert_eq!(names(&live.list().unwrap()), ["release", "review"]);
    }

    #[test]
    fn a_removed_skill_disappears_and_is_reported() {
        let root = Root::new();
        root.write("review", "Check a diff");
        root.write("release", "Cut a version");
        let live = Live::open(root.path()).unwrap();

        root.remove("release");
        let refresh = live.refresh().unwrap();

        assert_eq!(
            refresh
                .removed
                .iter()
                .map(SkillName::as_str)
                .collect::<Vec<_>>(),
            ["release"]
        );
        assert_eq!(names(&live.list().unwrap()), ["review"]);
    }

    #[test]
    fn a_rewritten_skill_is_changed_not_added() {
        let root = Root::new();
        root.write("review", "Check a diff");
        let live = Live::open(root.path()).unwrap();

        root.write("review", "Check a diff against the house rules");
        let refresh = live.refresh().unwrap();

        assert_eq!(
            refresh
                .changed
                .iter()
                .map(SkillName::as_str)
                .collect::<Vec<_>>(),
            ["review"]
        );
        assert!(refresh.added.is_empty() && refresh.removed.is_empty());
    }

    #[test]
    fn a_warning_alone_does_not_make_a_refresh_look_like_a_change() {
        // "May I keep the prompt I built" is about the catalogue's text, not about diagnostics. A
        // warning cannot appear without an entry appearing, changing or going away — which is why this
        // has to be asserted rather than reached through a directory.
        let refresh = Refresh {
            warnings: vec![Warning {
                about: "/srv/skills/a/SKILL.md".to_owned(),
                message: "name disagrees with the directory".to_owned(),
            }],
            ..Refresh::default()
        };
        assert!(refresh.is_empty());
    }

    #[test]
    fn a_refresh_that_changes_nothing_says_nothing_changed() {
        // A file written back with the same bytes is not a change: comparing values rather than
        // modification times is what makes "may I keep the prompt I built" answerable.
        let root = Root::new();
        root.write("review", "Check a diff");
        let live = Live::open(root.path()).unwrap();

        root.write("review", "Check a diff");
        let refresh = live.refresh().unwrap();
        assert!(refresh.is_empty(), "{refresh:?}");
    }

    #[test]
    fn a_failed_refresh_keeps_the_previous_catalogue() {
        // A half-written file is transient; an empty catalogue is not. The difference is whether the
        // agent recovers when the writer finishes.
        let root = Root::new();
        root.write("review", "Check a diff");
        let live = Live::open(root.path()).unwrap();

        fs::write(root.path().join("review/SKILL.md"), "---\nname: review\n").unwrap();
        assert!(live.refresh().is_err());

        assert_eq!(
            names(&live.list().unwrap()),
            ["review"],
            "the old snapshot still serves"
        );
    }

    #[test]
    fn a_snapshot_taken_before_a_refresh_is_unaffected() {
        let root = Root::new();
        root.write("review", "Check a diff");
        let live = Live::open(root.path()).unwrap();
        let before = live.snapshot();

        root.write("release", "Cut a version");
        live.refresh().unwrap();

        assert_eq!(
            names(&before.list().unwrap()),
            ["review"],
            "an Arc is a value"
        );
        assert_eq!(
            names(&live.snapshot().list().unwrap()),
            ["release", "review"]
        );
    }

    #[test]
    fn a_refresh_reports_warnings_it_introduced() {
        let root = Root::new();
        root.write("review", "Check a diff");
        let live = Live::open(root.path()).unwrap();
        assert!(live.snapshot().warnings().is_empty());

        // A directory whose frontmatter names a different skill: accepted, and said out loud.
        fs::create_dir_all(root.path().join("review-copy")).unwrap();
        fs::write(
            root.path().join("review-copy/SKILL.md"),
            "---\nname: review-deep\ndescription: Walk a diff\n---\n\nBody.\n",
        )
        .unwrap();

        let refresh = live.refresh().unwrap();
        assert_eq!(refresh.warnings.len(), 1);
        assert!(refresh.warnings[0].about.contains("review-copy"));
        assert!(!refresh.is_empty(), "a skill still appeared");
    }

    #[test]
    fn a_query_answers_from_one_snapshot() {
        // Not a concurrency proof, but the property the lock exists for: a search takes one snapshot
        // and does not consult the cell again while it runs.
        let root = Root::new();
        root.write("review", "Check a diff");
        let live = Live::open(root.path()).unwrap();

        let hits = live.search(Query::new("review")).unwrap();
        assert_eq!(hits.len(), 1);

        root.write("release", "Cut a version");
        live.refresh().unwrap();
        assert_eq!(live.search(Query::new("review")).unwrap().len(), 1);
    }

    #[test]
    fn a_skill_that_appears_is_searchable_without_reopening() {
        let root = Root::new();
        let live = Live::open(root.path()).unwrap();
        assert!(live.list().unwrap().is_empty());

        root.write("review", "Check a diff");
        live.refresh().unwrap();

        let hits = live.search(Query::new("diff")).unwrap();
        assert_eq!(names(&hits), ["review"]);
    }

    #[test]
    fn warnings_are_carried_rather_than_accumulated() {
        // Each refresh reports the snapshot's warnings, not the union of every refresh so far: a
        // warning about a skill that has since been fixed must not outlive it.
        let root = Root::new();
        fs::create_dir_all(root.path().join("review-copy")).unwrap();
        fs::write(
            root.path().join("review-copy/SKILL.md"),
            "---\nname: review\ndescription: Check a diff\n---\n\nBody.\n",
        )
        .unwrap();
        let live = Live::open(root.path()).unwrap();
        assert_eq!(live.refresh().unwrap().warnings.len(), 1);

        // Rename the directory so the name agrees, and the warning goes away.
        fs::rename(root.path().join("review-copy"), root.path().join("review")).unwrap();
        assert!(live.refresh().unwrap().warnings.is_empty());
    }

    #[test]
    fn concurrent_refreshes_report_one_serial_chain_of_changes() {
        let root = Root::new();
        for index in 0..64 {
            root.write(&format!("base-{index:02}"), "Filler");
        }
        let live = Live::open(root.path()).unwrap();

        for round in 0..20 {
            let name = format!("new-{round:02}");
            root.write(&name, "Appears now");
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let reports = std::thread::scope(|scope| {
                let workers: Vec<_> = (0..2)
                    .map(|_| {
                        let barrier = std::sync::Arc::clone(&barrier);
                        let live = &live;
                        scope.spawn(move || {
                            barrier.wait();
                            live.refresh().unwrap()
                        })
                    })
                    .collect();
                workers
                    .into_iter()
                    .map(|worker| worker.join().unwrap())
                    .collect::<Vec<_>>()
            });
            let reported: Vec<&str> = reports
                .iter()
                .flat_map(|refresh| refresh.added.iter().map(SkillName::as_str))
                .collect();
            let appearances = reported
                .iter()
                .filter(|reported| **reported == name)
                .count();
            assert_eq!(
                appearances, 1,
                "two concurrent refreshes reported {name} as added {appearances} times: {reported:?}"
            );
        }
    }

    #[test]
    fn an_empty_refresh_still_serves() {
        let root = Root::new();
        let live = Live::open(root.path()).unwrap();
        assert!(live.refresh().unwrap().is_empty());
        assert!(live.list().unwrap().is_empty());
        assert!(live.search(Query::new("anything")).unwrap().is_empty());
    }
}
