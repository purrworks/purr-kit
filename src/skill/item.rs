use std::collections::BTreeMap;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

use super::SkillName;
use crate::error::{Error, Result};

/// The longest description the specification allows.
const MAX_DESCRIPTION: usize = 1024;

/// One skill a caller offers.
///
/// The shape follows the published Agent Skills layout rather than inventing one: a skill is a
/// **directory** whose entry point is always `SKILL.md`, and whose body may point at scripts and
/// references beside it. The body itself is not here. Reading it is the caller's job, inside the
/// same boundary as everything else, so this type only says where to look.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "SkillFields")]
pub struct Skill {
    /// The name the skill is known by.
    pub name: SkillName,
    /// One or two sentences: what it does, and when to reach for it.
    ///
    /// The length is capped where the specification caps it, because a prompt renders this line for
    /// every skill it offers.
    pub description: String,
    /// The skill's directory, in the platform's own notation.
    ///
    /// It must be **rooted** — `/srv/skills/review` on Unix, `C:\skills\review` on Windows — because a
    /// path that does not name a root is read against a working directory the reader does not have.
    /// Rooted is `has_root()`, not `is_absolute()`: the latter insists on a drive prefix and would
    /// reject `/srv/skills/review` on Windows, which names a place just as well as it does elsewhere.
    ///
    /// `purr-kit` never resolves it and never opens it: [`Skill::entry`] and [`Skill::resource`] join
    /// strings, and whether a file may be read is decided by whoever provides file access.
    pub directory: String,
    /// The optional fields the specification allows.
    pub meta: SkillMeta,
}

/// The wire shape of a [`Skill`].
///
/// Deserialization goes through [`Skill::new`] rather than assigning the fields above, so a catalogue
/// read from a configuration file rejects a relative directory and an empty description for the same
/// reason a directory scan does. The fields stay `pub`, so a value built by hand can still bypass both
/// rules — this closes the door a caller is most likely to walk through, not every door.
#[derive(Deserialize)]
struct SkillFields {
    name: SkillName,
    description: String,
    directory: String,
    #[serde(default)]
    meta: SkillMeta,
}

impl TryFrom<SkillFields> for Skill {
    type Error = Error;

    fn try_from(fields: SkillFields) -> Result<Self> {
        Self::new(
            fields.name,
            fields.description,
            fields.directory,
            fields.meta,
        )
    }
}

/// What the specification allows beyond a name and a description.
///
/// Carried rather than interpreted. `purr-kit` has no opinion about a licence or a version, so it
/// carries them without opening the file again; a directory reader normalises a YAML scalar to its
/// canonical text (`2.10` becomes `2.1`, `True` becomes `true`) because the field is a string.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SkillMeta {
    /// A licence name, or a file bundled with the skill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// What the skill needs from its environment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compatibility: Option<String>,
    /// Everything else the author wrote, one value per key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

impl Skill {
    /// Build one, checking what the specification says is required.
    ///
    /// # Errors
    ///
    /// The description is empty or longer than the specification allows, or the directory is not
    /// absolute.
    pub fn new(
        name: SkillName,
        description: impl Into<String>,
        directory: impl Into<String>,
        meta: SkillMeta,
    ) -> Result<Self> {
        let description = description.into();
        if description.is_empty() {
            return Err(Error::invalid("a skill needs a description").at("description"));
        }
        // Characters, not bytes: the specification caps the description at 1024 characters, and a
        // byte count would reject a valid Chinese description at roughly a third of its allowance.
        if description.chars().count() > MAX_DESCRIPTION {
            return Err(Error::invalid(format!(
                "a skill description is at most {MAX_DESCRIPTION} characters"
            ))
            .at("description"));
        }
        let directory = directory.into();
        if !Path::new(&directory).has_root() {
            return Err(Error::invalid("a skill directory must be rooted").at("directory"));
        }
        Ok(Self {
            name,
            description,
            directory,
            meta,
        })
    }

    /// The entry point: the `SKILL.md` inside the directory.
    #[must_use]
    pub fn entry(&self) -> String {
        join(&self.directory, "SKILL.md")
    }

    /// A resource inside the directory, such as `scripts/validate.py`.
    ///
    /// The relative argument is checked here because the check needs no filesystem: an absolute path
    /// or a `..` component is a path that leaves the directory, whatever the machine looks like. The
    /// second check is the file tree's, and it is the one that counts.
    ///
    /// # Errors
    ///
    /// The argument is absolute, or walks out of the directory.
    pub fn resource(&self, relative: &str) -> Result<String> {
        let relative = Path::new(relative);
        // `has_root` rather than `is_absolute`: on Windows a leading `\` or `/` is rooted without a
        // drive, and that is exactly a path that would escape the directory.
        // Three ways out, and `has_root` catches only the first two:
        //
        // - rooted (`/etc/passwd`, and on Windows `\x` without a drive);
        // - `..`, which walks outward one component at a time;
        // - a **prefix without a root**, such as `C:foo`. That one is neither rooted nor a parent, and
        //   `join` replaces the whole base path with it — the reason it is named separately.
        if relative.has_root()
            || relative
                .components()
                .any(|component| matches!(component, Component::ParentDir | Component::Prefix(_)))
        {
            return Err(
                Error::invalid("a skill resource is a path inside the skill directory")
                    .at("relative"),
            );
        }
        Ok(join(&self.directory, relative))
    }
}

/// Append a relative path to a directory in the platform's own notation.
fn join(directory: &str, relative: impl AsRef<Path>) -> String {
    Path::new(directory)
        .join(relative)
        .to_string_lossy()
        .into_owned()
}
