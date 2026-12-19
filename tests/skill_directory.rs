//! What a directory catalogue promises when it is read from a real tree.
//!
//! `src/skill/index/directory.rs` and `live.rs` assert one file at a time and one snapshot at a
//! time. These drive the pair a caller assembles — several roots merged by [`Sources`], and a [`Live`]
//! catalogue that is refreshed while it is being read — against trees this file creates under
//! `temp_dir()`, so what is asserted is the filesystem's behaviour rather than a fixture's.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use purr_kit::error::ErrorKind;
use purr_kit::search::Query;
use purr_kit::skill::index::{Directory, Live};
use purr_kit::skill::{Skill, SkillIndex, SkillName, Sources, find};

/// A root this test owns, and removes.
struct Root(PathBuf);

impl Root {
    fn new(label: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "purr-kit-skill-directory-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// One skill, and the manifest it lives in.
    fn write(&self, directory: &str, name: &str, description: &str) -> PathBuf {
        let directory = self.0.join(directory);
        fs::create_dir_all(&directory).unwrap();
        let manifest = directory.join("SKILL.md");
        fs::write(
            &manifest,
            format!(
                "---\nname: {name}\ndescription: {description}\n---\n\n# Body\n\nDo the work.\n"
            ),
        )
        .unwrap();
        manifest
    }

    fn remove(&self, directory: &str) {
        fs::remove_dir_all(self.0.join(directory)).unwrap();
    }

    fn rename(&self, from: &str, to: &str) {
        fs::rename(self.0.join(from), self.0.join(to)).unwrap();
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

#[tokio::test]
async fn the_first_root_keeps_a_name_the_second_also_offers() {
    let first = Root::new("first");
    let second = Root::new("second");
    first.write("review", "review", "Project rules.");
    first.write("release", "release", "Cut a version.");
    second.write("review", "review", "House rules.");
    second.write("deploy", "deploy", "Ship it.");

    let sources = Sources::new(vec![
        Box::new(Directory::open(first.path()).unwrap()),
        Box::new(Directory::open(second.path()).unwrap()),
    ]);

    let catalogue = sources.list().await.unwrap();
    assert_eq!(
        names(&catalogue),
        ["release", "review", "deploy"],
        "the shadowed copy is dropped, and the winner keeps its position"
    );

    // The winner says where it came from, so which copy is active is answerable from the catalogue.
    let review = find(&catalogue, &SkillName::new("review").unwrap()).unwrap();
    assert_eq!(review.description, "Project rules.");
    assert_eq!(
        Path::new(&review.directory),
        first.path().join("review"),
        "the first root keeps the name"
    );

    // `find` is an exact match: an offered name being a prefix of the requested name does not make
    // the longer name offered.
    assert!(
        find(&catalogue, &SkillName::new("review-deep").unwrap()).is_none(),
        "a longer name is not offered just because an offered name is its prefix"
    );
    assert!(
        find(&catalogue, &SkillName::new("releas").unwrap()).is_none(),
        "a name that prefixes an offered one is not an offered name either"
    );

    // Paging happens after the merge, and the probe a source is asked for is `offset + limit`: asked
    // for `limit` alone, the second root would answer `deploy` and stop, the merged catalogue would
    // be two entries long, and a page starting at two would be empty rather than `deploy`.
    let page = sources
        .search(Query::all().offset(2).limit(1))
        .await
        .unwrap();
    assert_eq!(
        names(&page),
        ["deploy"],
        "each root was asked for offset + limit, so the merged page still has its third entry"
    );
    let first_page = sources.search(Query::all().limit(2)).await.unwrap();
    assert_eq!(names(&first_page), ["release", "review"]);
    let middle = sources
        .search(Query::all().offset(1).limit(2))
        .await
        .unwrap();
    assert_eq!(names(&middle), ["review", "deploy"]);

    // Two roots offering one name is a preference; two skills in *one* root claiming one name is a
    // conflict, because `find` resolves a name to exactly one skill and disk order would decide
    // which. The two rules are different, and this is the one that refuses.
    let conflict = Root::new("conflict");
    conflict.write("review", "review", "Project rules.");
    conflict.write("review-copy", "review", "House rules.");
    let error = Directory::open(conflict.path()).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.field.as_deref(), Some("name"));
}

#[tokio::test]
async fn a_skill_whose_name_disagrees_with_its_directory_loads_with_a_warning() {
    let root = Root::new("warning");
    let manifest = root.write("alpha", "beta", "Answer a question.");
    root.write("gamma", "gamma", "Summarise a change.");

    let directory = Directory::open(root.path()).unwrap();
    let skills = directory.list().await.unwrap();
    assert_eq!(
        names(&skills),
        ["beta", "gamma"],
        "the mismatched skill is loaded, not refused"
    );

    // The frontmatter name is the one a model reads, and it wins over the directory.
    let beta = find(&skills, &SkillName::new("beta").unwrap()).unwrap();
    assert_eq!(beta.description, "Answer a question.");
    assert_eq!(
        Path::new(&beta.directory),
        root.path().join("alpha"),
        "the directory still says where the body is"
    );

    // Exactly one warning, because one skill disagrees; an agreeing name is not a warning.
    assert_eq!(directory.warnings().len(), 1, "{:?}", directory.warnings());
    let warning = &directory.warnings()[0];
    assert_eq!(
        Path::new(&warning.about),
        manifest,
        "the warning names the file a person can open"
    );
    assert!(warning.message.contains("beta"), "{}", warning.message);
    assert!(warning.message.contains("alpha"), "{}", warning.message);

    assert!(
        find(&skills, &SkillName::new("alpha").unwrap()).is_none(),
        "the directory name is not a name the catalogue answers to"
    );
}

#[tokio::test]
async fn a_refresh_that_fails_keeps_the_catalogue_serving() {
    let root = Root::new("failed-refresh");
    root.write("review", "review", "Check a diff.");
    let live = Live::open(root.path()).unwrap();
    assert_eq!(
        live.list().await.unwrap().len(),
        1,
        "the fixture must have loaded before it is broken"
    );

    // A root that is not there: the mount went away.
    fs::remove_dir_all(root.path()).unwrap();
    let missing = live.refresh().unwrap_err();
    assert_eq!(missing.kind, ErrorKind::NotFound);
    assert_eq!(missing.field.as_deref(), Some("directory"));
    let served = live.snapshot().list().await.unwrap();
    assert_eq!(
        names(&served),
        ["review"],
        "an error is not an empty catalogue"
    );

    // A tree that is there and broken: the writer left a file half-written.
    root.write("review", "review", "Check a diff.");
    fs::create_dir_all(root.path().join("broken")).unwrap();
    fs::write(root.path().join("broken/SKILL.md"), "# no frontmatter\n").unwrap();
    let invalid = live.refresh().unwrap_err();
    assert_eq!(invalid.kind, ErrorKind::Invalid);
    assert_eq!(invalid.field.as_deref(), Some("frontmatter"));
    assert_eq!(
        names(&live.snapshot().list().await.unwrap()),
        ["review"],
        "the snapshot from before the failure still serves"
    );
}

#[tokio::test]
async fn a_refresh_reports_added_changed_removed_and_forgets_a_fixed_warning() {
    let root = Root::new("refresh");
    root.write("alpha", "alpha", "First skill.");
    root.write("beta", "beta", "Second skill.");
    // A directory that disagrees with its frontmatter: accepted, with a warning about the directory.
    root.write("delta-copy", "delta", "Third skill.");

    let live = Live::open(root.path()).unwrap();
    assert_eq!(
        live.snapshot().warnings().len(),
        1,
        "the fixture must carry the warning the refresh is about to forget"
    );

    root.write("gamma", "gamma", "Fourth skill.");
    root.write("beta", "beta", "Second skill, rewritten.");
    root.remove("alpha");
    // The fix is the directory: the frontmatter name was right, and the skill keeps it, while the
    // directory it reports changes with the rename.
    root.rename("delta-copy", "delta");

    let refresh = live.refresh().unwrap();
    let added: Vec<&str> = refresh.added.iter().map(SkillName::as_str).collect();
    let changed: Vec<&str> = refresh.changed.iter().map(SkillName::as_str).collect();
    let removed: Vec<&str> = refresh.removed.iter().map(SkillName::as_str).collect();
    assert_eq!(added, ["gamma"], "one skill appeared: {refresh:?}");
    assert_eq!(
        changed,
        ["beta", "delta"],
        "a rewritten description and a renamed directory are changes: {refresh:?}"
    );
    assert_eq!(removed, ["alpha"], "one skill disappeared: {refresh:?}");
    assert!(!refresh.is_empty());

    // The refresh carries the snapshot's warnings, not the union of every warning so far: the fixed
    // skill no longer warns, so neither answer does.
    assert!(
        refresh.warnings.is_empty(),
        "a warning for a fixed skill must not outlive it: {:?}",
        refresh.warnings
    );
    assert!(live.snapshot().warnings().is_empty());

    let catalogue = live.list().await.unwrap();
    assert_eq!(names(&catalogue), ["beta", "delta", "gamma"]);
    let beta = find(&catalogue, &SkillName::new("beta").unwrap()).unwrap();
    assert_eq!(beta.description, "Second skill, rewritten.");
    let delta = find(&catalogue, &SkillName::new("delta").unwrap()).unwrap();
    assert_eq!(
        Path::new(&delta.directory),
        root.path().join("delta"),
        "the renamed directory is what the refreshed catalogue reports"
    );
}
