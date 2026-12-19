//! A catalogue built by walking a directory of `SKILL.md` files.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde::Deserialize;

use crate::error::{Error, ErrorKind, Result};
use crate::search::{Bm25, Document, Query};
use crate::skill::{Skill, SkillIndex, SkillMeta, SkillName, Warning};
use crate::tracing::{Marked, event};

/// The entry point every skill directory has.
const ENTRY: &str = "SKILL.md";

/// The fence that opens and closes a frontmatter block.
const FENCE: &str = "---";

/// The largest `SKILL.md` worth reading.
///
/// A limit rather than no limit: a skill is an instruction, and a megabyte of it is either a mistake
/// or a binary with the wrong extension. Refusing is cheaper than parsing it and finding out.
const MAX_BYTES: usize = 1 << 20;

/// A catalogue read from a directory.
///
/// Read **once**, at [`Directory::open`]: the frontmatter is parsed then, so a broken entry is reported
/// where the caller can act on it, rather than on the turn that needed the skill. Asking the catalogue
/// questions afterwards touches no files, which is what makes it safe to render on every turn.
///
/// It is a snapshot. A skill added afterwards is not in it; open the directory again.
///
/// The snapshot is synchronous for inspection and rendering: [`Directory::skills`] borrows the
/// entries, and the async [`SkillIndex`] methods perform no I/O and resolve from this in-memory
/// catalogue without creating a runtime, thread or background task, so a local catalogue can sit
/// beside remote indexes in [`Sources`](crate::skill::Sources).
#[derive(Debug)]
pub struct Directory {
    skills: Vec<Skill>,
    ranker: Bm25,
    warnings: Vec<Warning>,
}

impl Directory {
    /// Read every skill under `root`.
    ///
    /// Reading is spread across a few threads at the threshold — sixty-four skills — because the reads
    /// are independent and dominate the cost; below it the threads cost more than they save. The result
    /// is the same either way, including which error is reported first.
    ///
    /// A subdirectory counts as a skill when it holds `SKILL.md`. Anything else is skipped, because a
    /// skills root may also hold a `README` or a shared `scripts/` — those are not claims to be a
    /// skill. A `SKILL.md` that cannot be parsed is an **error** rather than a skip: it does claim to
    /// be one, and dropping it would leave an agent wondering why a skill it was told about never
    /// appears.
    ///
    /// A relative `root` is resolved against the working directory, because [`Skill::directory`] must
    /// be rooted: a path read against a working directory the reader does not have names nothing.
    ///
    /// # Errors
    ///
    /// The root cannot be read or is not a directory, a `SKILL.md` is over the 1 MiB limit or has an
    /// empty body, an entry has no frontmatter, the frontmatter is not valid YAML or lacks a required
    /// field, a required field breaks the specification's rules, or two skills claim one name.
    ///
    /// The duplicate check exists **because** a frontmatter name is kept when it disagrees with its
    /// directory: two directories can therefore claim one name, and `find` resolves a name to exactly
    /// one skill. Precedence between *roots* is [`Sources`](crate::skill::Sources), which is told the
    /// order.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let marked = Marked::now();
        let root = absolute(root.into())?;

        let entries =
            fs::read_dir(&root).map_err(|error| unreadable("the skills root", &root, error))?;
        // Two passes: the entries are cheap to enumerate, and knowing how many there are is what lets
        // the reading be spread across cores without spawning threads for four skills.
        let mut manifests: Vec<PathBuf> = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|error| unreadable("the skills root", &root, error))?;
            let path = entry.path();
            // `read_dir` already knows this on the platforms where the directory entry carries its
            // type; asking `path.is_dir()` would be a `stat` that repeats it. A symlink is the one case
            // that needs the question asked again — following one is how people share a skill between
            // two roots, and it cannot recurse because this walk does not descend.
            let is_directory = match entry.file_type() {
                Ok(kind) if kind.is_symlink() => path.is_dir(),
                Ok(kind) => kind.is_dir(),
                Err(error) => return Err(unreadable("a skill entry", &path, error)),
            };
            if !is_directory {
                continue;
            }
            // The directory name is checked only once `SKILL.md` is known to exist: a non-UTF-8
            // directory holding no entry point is not a skill, while a skill whose path cannot be
            // represented without loss is refused rather than reported lossily.
            manifests.push(path);
        }

        // Sorted because the entries come back in disk order, and the *first* error reported would
        // otherwise differ between two machines with the same broken catalogue. The cost is nothing
        // next to the reads.
        manifests.sort();

        // Reading is the dominant cost of opening a catalogue — roughly eighteen microseconds of
        // syscalls per skill, against a few hundred bytes — and the reads are independent. Below a
        // threshold the threads cost more than they save, so small roots stay serial.
        let parsed = if manifests.len() >= PARALLEL_THRESHOLD {
            read_in_parallel(&manifests)
        } else {
            manifests.iter().map(|path| read_one(path)).collect()
        };

        let mut skills = Vec::with_capacity(parsed.len());
        let mut warnings = Vec::new();
        for item in parsed {
            let Some((skill, warning)) = item? else {
                continue;
            };
            if let Some(warning) = warning {
                warnings.push(warning);
            }
            skills.push(skill);
        }

        // Declared order, because a prompt renders this list: two runs must not shuffle the same
        // skills, or a cached prefix of the conversation stops matching.
        skills.sort_by(|left, right| left.name.cmp(&right.name));

        // The same reason as the skills: a caller renders these, so disk order would make the list
        // move between two runs.
        warnings.sort_by(|left, right| left.about.cmp(&right.about));

        // Now that a name may differ from its directory, two directories can claim one name. That is a
        // conflict rather than a preference: `find` resolves a name to one skill, and which of the two
        // it returned would be an accident of disk order.
        for pair in skills.windows(2) {
            if pair[0].name == pair[1].name {
                return Err(Error::invalid(format!(
                    "two skills claim the name {} (`{}` and `{}`)",
                    pair[0].name, pair[0].directory, pair[1].directory
                ))
                .at("name"));
            }
        }

        let ranker = Bm25::new(skills.iter().map(|skill| Document {
            name: skill.name.as_str(),
            description: &skill.description,
        }));
        // How long a catalogue took to read is the fact a caller cannot get back: it holds the skills
        // and their warnings (and their counts), not the interval that produced them, and a root that
        // used to open in twelve milliseconds and now takes two seconds is a mount nobody noticed
        // was remote.
        event!(info, millis = marked.millis(), "skills.opened");
        Ok(Self {
            skills,
            ranker,
            warnings,
        })
    }

    /// The snapshot, synchronously, for a caller that wants to hold it.
    #[must_use]
    pub fn skills(&self) -> &[Skill] {
        &self.skills
    }

    /// What was accepted with a caveat.
    ///
    /// A name that disagrees with its directory is a violation of the specification that real skills
    /// commit anyway, so it is accepted rather than refused. This is where that decision is reported;
    /// a caller that drops the list has chosen to make it silent.
    #[must_use]
    pub fn warnings(&self) -> &[Warning] {
        &self.warnings
    }
}

#[async_trait]
impl SkillIndex for Directory {
    /// Ranked by relevance: a hit in the name outweighs the same hit in the description, and a term
    /// prefix matches at a discount.
    ///
    /// An empty query returns everything in name order, which is the order [`SkillIndex::list`] gives:
    /// one answer for "show me what there is", one for "find me something".
    async fn search(&self, query: Query<'_>) -> Result<Vec<Skill>> {
        let text = query.text.trim();
        let ranked: Vec<&Skill> = if text.is_empty() {
            self.skills.iter().collect()
        } else {
            self.ranker
                .rank(text)
                .into_iter()
                .map(|index| &self.skills[index])
                .collect()
        };
        Ok(ranked
            .into_iter()
            .skip(query.offset)
            .take(query.limit.unwrap_or(usize::MAX))
            .cloned()
            .collect())
    }

    async fn list(&self) -> Result<Vec<Skill>> {
        Ok(self.skills.clone())
    }
}

/// The fields the specification defines. Anything else is ignored, because the specification allows
/// extensions and a reader that rejected them would refuse valid skills.
#[derive(Debug, Deserialize)]
struct Frontmatter {
    name: String,
    description: String,
    #[serde(default)]
    license: Option<String>,
    #[serde(default)]
    compatibility: Option<String>,
    #[serde(default)]
    metadata: BTreeMap<String, yaml_serde::Value>,
}

/// Read one skill from the text of its `SKILL.md`.
///
/// Separate from [`Directory::open`] so the rules are testable without a filesystem: everything below
/// is a decision about one file, and the filesystem only decides which files to hand over.
fn parse(directory: &str, path: &Path, source: &str) -> Result<(Skill, Option<Warning>)> {
    // An editor writes a byte-order mark often enough that refusing the file would drop a usable
    // skill, and the mark is invisible in every editor that writes it.
    let source = source.strip_prefix('\u{feff}').unwrap_or(source);

    let (frontmatter, body) = split(source).ok_or_else(|| {
        Error::invalid(format!(
            "{}: a skill opens with a `{FENCE}` frontmatter block",
            path.join(ENTRY).display()
        ))
        .at("frontmatter")
    })?;

    let parsed: Frontmatter = yaml_serde::from_str(frontmatter).map_err(|error| {
        Error::invalid(format!("{}: {error}", path.join(ENTRY).display())).at("frontmatter")
    })?;

    if body.trim().is_empty() {
        return Err(Error::invalid(format!(
            "{}: a skill with no body instructs nothing",
            path.join(ENTRY).display()
        ))
        .at("SKILL.md"));
    }

    // The specification requires the two to agree, and third-party skills violate it often enough
    // that refusing them would refuse skills that work. Accepted, and said out loud: `name` is what a
    // model sees, so it has to be the one in the frontmatter.
    let warning = (parsed.name != directory).then(|| Warning {
        about: path.join(ENTRY).display().to_string(),
        message: format!(
            "the frontmatter says `{}` but the directory is `{directory}`",
            parsed.name
        ),
    });

    let mut metadata = BTreeMap::new();
    for (key, value) in &parsed.metadata {
        metadata.insert(key.clone(), scalar(value, path, key)?);
    }

    let Some(directory_path) = path.to_str() else {
        return Err(Error::invalid(format!(
            "{}: the skill directory path is not valid UTF-8",
            path.display()
        ))
        .at("directory"));
    };
    let name = SkillName::new(parsed.name).map_err(|error| located(error, path))?;
    let meta = SkillMeta {
        license: parsed.license,
        compatibility: parsed.compatibility,
        metadata,
    };
    let skill = Skill::new(name, parsed.description, directory_path, meta)
        .map_err(|error| located(error, path))?;
    Ok((skill, warning))
}

/// The frontmatter between the fences, and the body after them.
fn split(source: &str) -> Option<(&str, &str)> {
    let opening = source.lines().next()?;
    if opening.trim_end() != FENCE {
        return None;
    }
    let rest = &source[source.find('\n')? + 1..];

    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        if line.trim_end() == FENCE {
            let after = offset + line.len();
            return Some((&rest[..offset], rest.get(after..).unwrap_or_default()));
        }
        offset += line.len();
    }
    None
}

/// A metadata value as text.
///
/// The specification says these are strings, but `version: 2.1` is a YAML float and a scanner that
/// refused it would reject a skill over a quoting habit. Scalars are normalised to their canonical
/// text (`2.10` becomes `2.1`, `True` becomes `true`), not preserved byte for byte; a nested structure
/// is an error, because flattening it would invent a notation the author did not write.
fn scalar(value: &yaml_serde::Value, path: &Path, key: &str) -> Result<String> {
    match value {
        yaml_serde::Value::String(text) => Ok(text.clone()),
        yaml_serde::Value::Number(number) => Ok(number.to_string()),
        yaml_serde::Value::Bool(flag) => Ok(flag.to_string()),
        yaml_serde::Value::Null => Err(Error::invalid(format!(
            "{}: metadata `{key}` is empty; the specification allows strings, numbers and booleans",
            path.join(ENTRY).display()
        ))
        .at("metadata")),
        _ => Err(Error::invalid(format!(
            "{}: metadata `{key}` is a list or a map; the specification allows scalars",
            path.join(ENTRY).display()
        ))
        .at("metadata")),
    }
}

/// Put the file a failure came from in front of its message.
///
/// [`Skill::new`] and [`SkillName::new`] do not know where their input came from, and a rule broken
/// inside one of a hundred files is unfindable without the path.
fn located(error: Error, path: &Path) -> Error {
    Error {
        message: format!("{}: {}", path.join(ENTRY).display(), error.message),
        ..error
    }
}

/// One directory's outcome: the skill it holds, or `None` when it holds no entry point.
type Entry = Result<Option<(Skill, Option<Warning>)>>;

/// How many skills make threads worth spawning.
///
/// A thread costs tens of microseconds to start, so below this the serial path is faster and simpler.
const PARALLEL_THRESHOLD: usize = 64;

/// How many readers at once.
///
/// Four, not one per core: the work is syscalls on one filesystem, and past a handful of threads the
/// disk answers no faster while the machine's other work has less room.
const WORKERS: usize = 4;

/// Read and parse every manifest, spreading the reads across threads.
///
/// The results come back in the order the entries were given, so two runs of the same directory agree
/// about which error they report first.
fn read_in_parallel(manifests: &[PathBuf]) -> Vec<Entry> {
    let chunk = manifests.len().div_ceil(WORKERS.min(manifests.len()));
    // Every slot is written once and the scope waits for every worker, so the initial value is never
    // read; a panicking worker unwinds the whole call rather than leaving a gap.
    let mut slots: Vec<Entry> = vec![Ok(None); manifests.len()];

    std::thread::scope(|scope| {
        for (group, results) in manifests.chunks(chunk).zip(slots.chunks_mut(chunk)) {
            scope.spawn(move || {
                for (slot, path) in results.iter_mut().zip(group) {
                    *slot = read_one(path);
                }
            });
        }
    });

    slots
}

/// What one entry turns into.
/// `Ok(None)` when the directory holds no entry point: a root may keep a `README` or a `scripts/`
/// beside its skills, and those are not skills.
fn read_one(path: &Path) -> Entry {
    let manifest = path.join(ENTRY);
    let Some(source) = read_capped(&manifest)? else {
        return Ok(None);
    };
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return Err(Error::invalid(format!(
            "{}: a skill directory name is not valid UTF-8",
            path.display()
        ))
        .at("directory"));
    };
    parse(name, path, &source).map(Some)
}

/// Read a file, up to one byte past the limit.
///
/// `Ok(None)` when there is nothing to read — an absent entry point, or a broken symlink — because a
/// directory without `SKILL.md` is not a skill rather than a failure. Every other error is returned: a
/// file that exists and cannot be read is exactly the case a caller must hear about.
fn read_capped(manifest: &Path) -> Result<Option<String>> {
    let file = match fs::File::open(manifest) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(unreadable("a skill", manifest, error)),
    };
    // Bytes first, then the length, then UTF-8. Reading into a `String` would validate the cut: the cap
    // lands in the middle of a multi-byte character often enough that an oversized file would be
    // reported as "not valid UTF-8", which is a diagnosis of the reader rather than of the file.
    let mut bytes = Vec::new();
    file.take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| unreadable("a skill", manifest, error))?;
    if bytes.len() > MAX_BYTES {
        return Err(Error::invalid(format!(
            "{}: over the {MAX_BYTES}-byte limit",
            manifest.display()
        ))
        .at("SKILL.md"));
    }
    String::from_utf8(bytes).map(Some).map_err(|error| {
        Error::invalid(format!("{}: not valid UTF-8: {error}", manifest.display())).at("directory")
    })
}

/// Resolve a root against the working directory, once.
///
/// Once is the point: [`Skill::directory`] must be rooted, and a caller that keeps a root across a
/// `chdir` must not have it mean a different directory afterwards.
///
/// `is_absolute` rather than `has_root`, which is the opposite of the choice in [`Skill::resource`]: a
/// path that is rooted without a drive — `/srv/skills` on Windows — is relative to the current drive,
/// and joining the working directory is exactly the right reading of it. There, the question was
/// whether the path escapes; here it is whether the path is complete. A path that is still not
/// absolute after joining — a Windows drive-relative `C:skills`, which replaces the base instead of
/// extending it — is refused rather than read against a drive's current directory later.
pub(super) fn absolute(root: PathBuf) -> Result<PathBuf> {
    let root = if root.is_absolute() {
        root
    } else {
        std::env::current_dir()
            .map_err(|error| {
                Error::invalid(format!("cannot resolve the skills root: {error}")).at("directory")
            })?
            .join(root)
    };
    if !root.is_absolute() {
        return Err(Error::invalid(format!(
            "the skills root {} does not resolve to an absolute path",
            root.display()
        ))
        .at("directory"));
    }
    if root.to_str().is_none() {
        return Err(Error::invalid(format!(
            "the skills root {} is not valid UTF-8",
            root.display()
        ))
        .at("directory"));
    }
    Ok(root)
}

/// A filesystem failure, with the path it happened on.
///
/// A missing path keeps [`ErrorKind::NotFound`] rather than becoming `Invalid`: a program branches on
/// `kind`, and "the mount is not there" is a different answer from "the YAML is broken" — one is worth
/// retrying with a fixed environment, the other needs the file fixed.
fn unreadable(what: &str, path: &Path, error: std::io::Error) -> Error {
    let kind = match error.kind() {
        std::io::ErrorKind::NotFound => ErrorKind::NotFound,
        std::io::ErrorKind::PermissionDenied => ErrorKind::Denied,
        _ => ErrorKind::Invalid,
    };
    Error {
        kind,
        field: Some("directory".to_owned()),
        message: format!("cannot read {what} at {}: {error}", path.display()),
        retry_after_millis: None,
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn skill_md(frontmatter: &str) -> String {
        format!("---\n{frontmatter}---\n\n# Body\n\nAnything here.\n")
    }

    fn skill_of(name: &str, frontmatter: &str) -> Skill {
        parse_named(name, frontmatter).unwrap().0
    }

    fn parse_named(name: &str, frontmatter: &str) -> Result<(Skill, Option<Warning>)> {
        parse(
            name,
            Path::new(&format!("/srv/skills/{name}")),
            &skill_md(frontmatter),
        )
    }

    #[test]
    fn the_required_fields_are_read_and_the_optional_ones_kept() {
        let skill = skill_of(
            "pdf-tables",
            "name: pdf-tables\ndescription: Extract tables\ndescription_extra: ignored\nlicense: MIT\ncompatibility: Requires python3\nmetadata:\n  version: 2.1\n  stable: true\n",
        );

        assert_eq!(skill.name.as_str(), "pdf-tables");
        assert_eq!(skill.description, "Extract tables");
        // The separator is the platform's, so the rule is asserted as a rule: the entry point is
        // `SKILL.md` inside the skill's directory.
        assert_eq!(skill.directory, "/srv/skills/pdf-tables");
        assert!(
            skill.entry().starts_with(&skill.directory),
            "{}",
            skill.entry()
        );
        assert_eq!(
            Path::new(&skill.entry())
                .file_name()
                .and_then(|name| name.to_str()),
            Some("SKILL.md")
        );
        assert_eq!(skill.meta.license.as_deref(), Some("MIT"));
        assert_eq!(
            skill.meta.compatibility.as_deref(),
            Some("Requires python3")
        );
        assert_eq!(
            skill.meta.metadata["version"], "2.1",
            "a float is kept as text"
        );
        assert_eq!(skill.meta.metadata["stable"], "true");
    }

    #[test]
    fn a_name_that_disagrees_with_its_directory_is_accepted_with_a_warning() {
        // Third-party skills violate this rule often enough that refusing them refuses skills that
        // work. The name in the frontmatter is what a model sees, so it is the one kept — and the
        // disagreement is reported rather than swallowed.
        let (skill, warning) = parse_named(
            "pdf-tables",
            "name: pdf-table\ndescription: Extract tables\n",
        )
        .unwrap();

        assert_eq!(skill.name.as_str(), "pdf-table", "the frontmatter wins");
        assert_eq!(skill.directory, "/srv/skills/pdf-tables");

        let warning = warning.unwrap();
        // The separator is the platform's, so the rule is asserted as a rule: a path a human can open,
        // naming the file the warning came from.
        assert!(
            warning.about.starts_with(&skill.directory),
            "{}",
            warning.about
        );
        assert_eq!(
            Path::new(&warning.about)
                .file_name()
                .and_then(|name| name.to_str()),
            Some("SKILL.md")
        );
        assert!(warning.message.contains("pdf-table"), "{}", warning.message);
        assert!(
            warning.message.contains("pdf-tables"),
            "{}",
            warning.message
        );
    }

    #[test]
    fn an_agreeing_name_produces_no_warning() {
        let (_, warning) =
            parse_named("review", "name: review\ndescription: Check a diff\n").unwrap();
        assert!(warning.is_none());
    }

    #[test]
    fn a_byte_order_mark_does_not_hide_the_frontmatter() {
        // Editors write one, and it is invisible in the editor that wrote it. Treating it as text
        // would make the opening `---` unrecognisable and drop a perfectly good skill.
        let source = format!(
            "\u{feff}{}",
            skill_md("name: review\ndescription: Check a diff\n")
        );
        let (skill, _) = parse("review", Path::new("/srv/skills/review"), &source).unwrap();
        assert_eq!(skill.name.as_str(), "review");
    }

    #[test]
    fn a_skill_with_no_body_is_refused() {
        // A frontmatter block and nothing after it names a skill that instructs nothing.
        let error = parse(
            "review",
            Path::new("/srv/skills/review"),
            "---\nname: review\ndescription: Check a diff\n---\n\n   \n",
        )
        .unwrap_err();
        assert_eq!(error.field.as_deref(), Some("SKILL.md"));
    }

    #[test]
    fn a_file_without_frontmatter_is_an_error_not_a_skip() {
        let error =
            parse("review", Path::new("/srv/skills/review"), "# Just a body\n").unwrap_err();
        assert_eq!(error.field.as_deref(), Some("frontmatter"));

        let unterminated = parse(
            "review",
            Path::new("/srv/skills/review"),
            "---\nname: review\ndescription: Check a diff\n",
        )
        .unwrap_err();
        assert_eq!(unterminated.field.as_deref(), Some("frontmatter"));
    }

    #[test]
    fn invalid_yaml_names_the_file() {
        let error = parse_named("review", "name: review\ndescription: [unclosed\n").unwrap_err();
        assert_eq!(error.field.as_deref(), Some("frontmatter"));
        assert!(
            error.message.contains("SKILL.md"),
            "a rule broken in one of a hundred files needs the path: {}",
            error.message
        );
    }

    #[test]
    fn a_required_field_that_breaks_the_specification_names_the_file() {
        // `SkillName`'s rules are the specification's; the error it raises must still say which file.
        let error = parse_named(
            "With Space",
            "name: With Space\ndescription: Check a diff\n",
        )
        .unwrap_err();
        assert_eq!(error.field.as_deref(), Some("name"));
        assert!(error.message.contains("SKILL.md"), "{}", error.message);

        let empty = parse_named("review", "name: review\ndescription: \"\"\n").unwrap_err();
        assert_eq!(empty.field.as_deref(), Some("description"));
    }

    #[test]
    fn metadata_must_be_scalars() {
        // Flattening a nested map would invent a notation the author did not write.
        let error = parse_named(
            "review",
            "name: review\ndescription: Check a diff\nmetadata:\n  nested:\n    key: value\n",
        )
        .unwrap_err();
        assert_eq!(error.field.as_deref(), Some("metadata"));
    }

    #[test]
    fn a_quoted_description_keeps_its_colons() {
        let skill = skill_of(
            "review",
            "name: review\ndescription: \"Review: check a diff\"\n",
        );
        assert_eq!(skill.description, "Review: check a diff");
    }

    /// A directory that removes itself.
    struct Root(PathBuf);

    impl Root {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "purr-kit-skills-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn write(&self, relative: &str, contents: &str) -> PathBuf {
            let path = self.0.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, contents).unwrap();
            path
        }
    }

    impl Drop for Root {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_root_is_walked_and_a_directory_without_an_entry_is_not_a_skill() {
        let root = Root::new();
        root.write(
            "review/SKILL.md",
            &skill_md("name: review\ndescription: Check a diff\n"),
        );
        root.write(
            "release/SKILL.md",
            &skill_md("name: release\ndescription: Cut a version\n"),
        );
        root.write("README.md", "not a skill");
        root.write("scripts/helper.py", "print('shared')");
        root.write("empty/notes.txt", "a directory without SKILL.md");

        let directory = Directory::open(&root.0).unwrap();
        let names: Vec<_> = directory.skills().iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            ["release", "review"],
            "declared order, not disk order"
        );

        // The path it reports is the directory the entry lives in, and it is rooted.
        assert!(directory.skills()[1].directory.ends_with("review"));
        assert!(Path::new(&directory.skills()[1].directory).has_root());
    }

    #[test]
    fn a_broken_skill_fails_the_open_instead_of_disappearing() {
        let root = Root::new();
        root.write(
            "review/SKILL.md",
            &skill_md("name: review\ndescription: Check a diff\n"),
        );
        root.write("broken/SKILL.md", "# no frontmatter\n");

        let error = Directory::open(&root.0).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("frontmatter"));
        assert!(error.message.contains("broken"), "{}", error.message);
    }

    #[test]
    fn a_warning_reaches_the_caller_through_the_directory() {
        let root = Root::new();
        root.write(
            "review-copy/SKILL.md",
            &skill_md("name: review\ndescription: Check a diff\n"),
        );

        let directory = Directory::open(&root.0).unwrap();
        assert_eq!(directory.skills().len(), 1, "it still loaded");
        assert_eq!(directory.warnings().len(), 1, "and it said why");

        let warning = &directory.warnings()[0];
        assert!(warning.about.contains("review-copy"), "{}", warning.about);
        assert!(warning.message.contains("review"), "{}", warning.message);
    }

    #[test]
    fn two_skills_claiming_one_name_is_a_conflict() {
        // Reachable only because a name may differ from its directory, and it has to be a conflict:
        // `find` resolves a name to exactly one skill, so which of the two it returned would be an
        // accident of disk order. The message names both places, which is what a person needs to
        // decide which one to rename.
        let root = Root::new();
        root.write(
            "review/SKILL.md",
            &skill_md("name: review\ndescription: Check a diff\n"),
        );
        root.write(
            "review-copy/SKILL.md",
            &skill_md("name: review\ndescription: Duplicate\n"),
        );

        let error = Directory::open(&root.0).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("name"));
        assert!(error.message.contains("review-copy"), "{}", error.message);
        assert!(
            error.message.contains("two skills claim the name"),
            "{}",
            error.message
        );
    }

    #[tokio::test]
    async fn a_search_is_ranked_and_a_blank_query_is_the_whole_catalogue() {
        let root = Root::new();
        root.write(
            "review/SKILL.md",
            &skill_md("name: review\ndescription: Check a diff\n"),
        );
        root.write(
            "archive/SKILL.md",
            &skill_md("name: archive\ndescription: Keep old review notes\n"),
        );

        let directory = Directory::open(&root.0).unwrap();

        // The name hit wins over the description hit.
        let ranked: Vec<_> = directory
            .search(Query::new("review"))
            .await
            .unwrap()
            .iter()
            .map(|skill| skill.name.as_str().to_owned())
            .collect();
        assert_eq!(ranked, ["review", "archive"]);

        // A prefix finds the longer name.
        assert_eq!(directory.search(Query::new("arch")).await.unwrap().len(), 1);

        // A blank query is the listing, in name order.
        let all: Vec<_> = directory
            .search(Query::new("  "))
            .await
            .unwrap()
            .iter()
            .map(|skill| skill.name.as_str().to_owned())
            .collect();
        assert_eq!(all, ["archive", "review"]);

        assert!(
            directory
                .search(Query::new("kubernetes"))
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_file_written_on_windows_is_read() {
        // CRLF everywhere, including the fences: `trim_end` handles the carriage return, and this pins
        // it, because a stray `\r` would make the fences unrecognisable.
        let source = "---\r\nname: review\r\ndescription: Check a diff\r\n---\r\n\r\nBody.\r\n";
        let (skill, warning) = parse("review", Path::new("/srv/skills/review"), source).unwrap();
        assert_eq!(skill.name.as_str(), "review");
        assert_eq!(skill.description, "Check a diff");
        assert!(warning.is_none());
    }

    #[test]
    fn a_block_scalar_description_is_read_whole() {
        // The reason a real parser is used instead of a line splitter: `>` folding is common in the
        // wild, and a hand-rolled reader would either drop the second line or keep the indentation.
        let skill = skill_of(
            "review",
            "name: review\ndescription: >\n  Check a diff against the house rules.\n  Use it before a commit.\n",
        );
        assert_eq!(
            skill.description,
            "Check a diff against the house rules. Use it before a commit.\n"
        );
    }

    #[test]
    fn a_file_that_is_not_utf8_is_an_error() {
        let root = Root::new();
        fs::create_dir_all(root.0.join("broken")).unwrap();
        fs::write(root.0.join("broken/SKILL.md"), [0xff_u8, 0xfe, 0x00]).unwrap();

        let error = Directory::open(&root.0).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("directory"));
        assert!(error.message.contains("broken"), "{}", error.message);
        assert!(error.message.contains("UTF-8"), "{}", error.message);
    }

    #[test]
    fn a_root_that_is_a_file_is_an_error() {
        let root = Root::new();
        let file = root.0.join("not-a-directory");
        fs::write(&file, "x").unwrap();

        let error = Directory::open(&file).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("directory"));
    }

    #[test]
    fn an_empty_frontmatter_block_names_the_missing_field() {
        let error = parse(
            "review",
            Path::new("/srv/skills/review"),
            "---\n---\n\nBody.\n",
        )
        .unwrap_err();
        assert_eq!(error.field.as_deref(), Some("frontmatter"));
    }

    #[test]
    fn the_walk_does_not_descend() {
        // A skill is a direct child of the root. Descending would make a root with a `vendor/` folder
        // silently adopt somebody else's catalogue.
        let root = Root::new();
        root.write(
            "vendor/review/SKILL.md",
            &skill_md("name: review\ndescription: Nested\n"),
        );

        assert!(Directory::open(&root.0).unwrap().skills().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_skill_directory_is_followed() {
        // Sharing one skill between two roots by symlink is common enough that skipping it would be a
        // silent omission.
        let root = Root::new();
        let real = Root::new();
        real.write(
            "review/SKILL.md",
            &skill_md("name: review\ndescription: Check a diff\n"),
        );
        std::os::unix::fs::symlink(real.0.join("review"), root.0.join("review")).unwrap();

        let directory = Directory::open(&root.0).unwrap();
        assert_eq!(directory.skills().len(), 1);
        assert_eq!(directory.skills()[0].name.as_str(), "review");
    }

    #[test]
    fn a_skill_over_the_size_limit_is_refused_after_one_byte_past_it() {
        let root = Root::new();
        // Valid frontmatter, then padding: the limit is about the file, not about the parse.
        let mut source = skill_md("name: review\ndescription: Check a diff\n");
        source.push_str(&"x".repeat(MAX_BYTES));
        root.write("review/SKILL.md", &source);

        let error = Directory::open(&root.0).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("SKILL.md"));
        assert!(error.message.contains("limit"), "{}", error.message);
    }

    #[test]
    fn a_skill_at_the_size_limit_is_read() {
        // The boundary belongs to the file, so exactly the limit is allowed: an off-by-one in the
        // comparison is invisible without this.
        let mut source = skill_md("name: review\ndescription: Check a diff\n");
        let padding = MAX_BYTES - source.len();
        source.push_str(&"x".repeat(padding));
        assert_eq!(source.len(), MAX_BYTES);

        let root = Root::new();
        root.write("review/SKILL.md", &source);
        assert_eq!(Directory::open(&root.0).unwrap().skills().len(), 1);
    }

    #[test]
    fn warnings_come_back_in_a_stable_order() {
        let root = Root::new();
        // Each directory's frontmatter names a *different* skill, which is what produces a warning.
        for (directory, name) in [
            ("aaa-copy", "aaa"),
            ("zzz-copy", "zzz"),
            ("mmm-copy", "mmm"),
        ] {
            root.write(
                &format!("{directory}/SKILL.md"),
                &skill_md(&format!("name: {name}\ndescription: Check a diff\n")),
            );
        }

        let directory = Directory::open(&root.0).unwrap();
        let about: Vec<&str> = directory
            .warnings()
            .iter()
            .map(|warning| warning.about.as_str())
            .collect();
        let mut sorted = about.clone();
        sorted.sort_unstable();
        assert_eq!(about, sorted, "warnings follow the paths, not the disk");
        assert_eq!(about.len(), 3);
    }

    #[test]
    fn a_file_over_the_limit_says_so_even_when_the_cut_splits_a_character() {
        // The cap reads `MAX_BYTES + 1` bytes. If the last of those is half of a multi-byte character,
        // a reader that validated before measuring would report "not valid UTF-8" about a file that is
        // merely too large, sending the author to look for the wrong problem.
        let root = Root::new();
        let mut source = skill_md("name: review\ndescription: Check a diff\n");
        while source.len() < MAX_BYTES - 1 {
            source.push('x');
        }
        source.push('表');
        assert!(source.len() > MAX_BYTES);
        root.write("review/SKILL.md", &source);

        let error = Directory::open(&root.0).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("SKILL.md"));
        assert!(error.message.contains("limit"), "{}", error.message);
    }

    #[test]
    fn a_root_over_the_threshold_is_read_apart_and_still_agrees_with_itself() {
        // The parallel path is only taken above `PARALLEL_THRESHOLD`, so every other test in this file
        // exercises the serial one. This one crosses the line and asserts what the threads must not
        // change: the count, the order, and the refusal of a broken entry.
        let root = Root::new();
        let count = PARALLEL_THRESHOLD + 16;
        for index in 0..count {
            root.write(
                &format!("skill-{index:03}/SKILL.md"),
                &skill_md(&format!(
                    "name: skill-{index:03}\ndescription: Skill {index}\n"
                )),
            );
        }
        // A directory beside them with no entry point must be skipped by both paths.
        root.write("notes/README.md", "not a skill");

        let directory = Directory::open(&root.0).unwrap();
        assert_eq!(directory.skills().len(), count);

        let names: Vec<&str> = directory
            .skills()
            .iter()
            .map(|skill| skill.name.as_str())
            .collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        assert_eq!(
            names, sorted,
            "the order is the same however the reads were spread"
        );
        assert_eq!(names[0], "skill-000");
        assert_eq!(names[count - 1], format!("skill-{:03}", count - 1));
    }

    #[test]
    fn a_broken_entry_fails_even_when_the_reads_are_spread() {
        let root = Root::new();
        for index in 0..PARALLEL_THRESHOLD + 4 {
            root.write(
                &format!("skill-{index:03}/SKILL.md"),
                &skill_md(&format!(
                    "name: skill-{index:03}\ndescription: Skill {index}\n"
                )),
            );
        }
        root.write("broken/SKILL.md", "# no frontmatter\n");

        let error = Directory::open(&root.0).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("frontmatter"));
        assert!(error.message.contains("broken"), "{}", error.message);
    }

    #[test]
    fn a_root_is_resolved_once_and_kept_resolved() {
        // A refresh happens later, possibly after a `chdir`. A root stored as given would then name a
        // different directory, so the resolution happens at construction.
        //
        // The absolute case cannot use a literal: `/srv/skills` is absolute on Unix and merely rooted
        // on Windows, where it means "this drive, \srv\skills". `current_dir` is absolute on both,
        // which is the predicate `absolute` actually uses.
        let here = std::env::current_dir().unwrap();
        assert_eq!(
            absolute(here.clone()).unwrap(),
            here,
            "absolute is unchanged"
        );

        for relative in ["skills", "./skills", "some/../skills"] {
            let relative_root = absolute(PathBuf::from(relative)).unwrap();
            assert!(relative_root.is_absolute(), "{relative_root:?}");
            assert_eq!(relative_root, here.join(relative));
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_drive_relative_root_is_refused_rather_than_left_unresolved() {
        // `C:skills` has a drive prefix but no root, and joining it replaces the working directory
        // instead of extending it. The result names something relative to that drive's current
        // directory, which is the drift `absolute` exists to remove.
        for root in ["C:skills", "c:skills\\nested"] {
            let error = absolute(PathBuf::from(root)).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Invalid, "{root}");
            assert_eq!(error.field.as_deref(), Some("directory"), "{root}");
            assert!(error.message.contains("absolute"), "{error:?}");
        }
    }

    #[test]
    fn a_missing_root_is_not_found_rather_than_invalid() {
        // A program branches on `kind`: a mount that is missing is worth retrying once the environment
        // is fixed, a malformed file is not.
        let error = Directory::open("/nonexistent/purr-kit/skills").unwrap_err();
        assert_eq!(error.kind, crate::error::ErrorKind::NotFound);
        assert_eq!(error.field.as_deref(), Some("directory"));
    }

    #[test]
    fn a_missing_root_is_an_error_not_an_empty_catalogue() {
        let error = Directory::open("/nonexistent/purr-kit/skills").unwrap_err();
        assert_eq!(error.field.as_deref(), Some("directory"));
    }

    #[tokio::test]
    async fn paging_applies_to_the_order_the_root_declares() {
        let root = Root::new();
        for name in ["alpha", "beta", "gamma"] {
            root.write(
                &format!("{name}/SKILL.md"),
                &skill_md(&format!("name: {name}\ndescription: Skill {name}\n")),
            );
        }
        let directory = Directory::open(&root.0).unwrap();

        let page = directory
            .search(Query::all().offset(1).limit(1))
            .await
            .unwrap();
        assert_eq!(page.len(), 1);
        assert_eq!(page[0].name.as_str(), "beta");

        // The boundaries the fixture in `catalogue.rs` cannot check: paging is applied by this type, not
        // by the trait's default methods.
        assert!(
            directory
                .search(Query::all().limit(0))
                .await
                .unwrap()
                .is_empty(),
            "zero asks for none of them"
        );
        assert!(
            directory
                .search(Query::all().offset(99))
                .await
                .unwrap()
                .is_empty(),
            "past the end is empty, not an error"
        );
        assert_eq!(
            directory.search(Query::new("GAMMA")).await.unwrap().len(),
            1,
            "the query is case-insensitive"
        );

        assert_eq!(directory.list().await.unwrap().len(), 3);
    }

    #[test]
    fn metadata_scalars_are_normalised_to_canonical_text() {
        let skill = skill_of(
            "review",
            "name: review\ndescription: Check a diff\nmetadata:\n  version: 2.10\n  stable: True\n",
        );
        assert_eq!(skill.meta.metadata["version"], "2.1");
        assert_eq!(skill.meta.metadata["stable"], "true");
    }

    #[cfg(unix)]
    #[test]
    fn a_non_utf8_skill_path_is_refused_rather_than_reported_lossily() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let path = Path::new(OsStr::from_bytes(b"/srv/\xff/review"));
        let error = parse(
            "review",
            path,
            &skill_md("name: review\ndescription: Check a diff\n"),
        )
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("directory"));
        assert!(error.message.contains("UTF-8"), "{}", error.message);
    }

    #[cfg(unix)]
    #[test]
    fn a_non_utf8_root_is_refused_rather_than_read_lossily() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let root = PathBuf::from(OsString::from_vec(b"/\xff/skills".to_vec()));
        let error = absolute(root).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert_eq!(error.field.as_deref(), Some("directory"));
        assert!(error.message.contains("UTF-8"), "{}", error.message);
    }

    #[cfg(unix)]
    #[test]
    fn a_permission_denied_manifest_is_denied_rather_than_invalid() {
        use std::os::unix::fs::PermissionsExt;

        let root = Root::new();
        root.write(
            "review/SKILL.md",
            &skill_md("name: review\ndescription: Check a diff\n"),
        );
        let manifest = root.0.join("review/SKILL.md");
        let original = fs::metadata(&manifest).unwrap().permissions();
        fs::set_permissions(&manifest, fs::Permissions::from_mode(0o000)).unwrap();
        let error = Directory::open(&root.0).unwrap_err();
        fs::set_permissions(&manifest, original).unwrap();
        assert_eq!(error.kind, ErrorKind::Denied, "{error:?}");
        assert_eq!(error.field.as_deref(), Some("directory"));
    }
}
