use std::collections::BTreeSet;

use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// The file boundary.
///
/// `read` and `write` list subtree roots; **empty means all**, which is the only
/// place a default can widen, so [`Files::normalized`] refuses the combinations
/// where that default would be an accident rather than a decision.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Files {
    /// Readable subtrees. Empty means all.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read: Vec<String>,
    /// Writable subtrees. Empty means all, unless `read_only` is set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub write: Vec<String>,
    /// Refuse every write. Mutually exclusive with `write`.
    #[serde(default)]
    pub read_only: bool,
}

impl Files {
    /// Reads everywhere, writes nowhere.
    ///
    /// An empty read list means "all" for [`Files::read`], so this is the whole host readable and no
    /// write allowed; a narrower readable set names its roots itself with `read_only: true`.
    #[must_use]
    pub fn read_only() -> Self {
        Self {
            read: Vec::new(),
            write: Vec::new(),
            read_only: true,
        }
    }

    /// Reads everywhere, writes nowhere.
    #[must_use]
    pub fn read_everything() -> Self {
        Self::read_only()
    }

    /// The canonical form, and the three combinations that cannot be enforced.
    ///
    /// Normalisation is lexical — cleaned, sorted, deduplicated by subtree, with a
    /// filesystem root folding the whole list — so two spellings of one boundary
    /// compare equal.
    pub fn normalized(&self) -> Result<Self> {
        let read = normalize_roots(&self.read)?;
        let write = normalize_roots(&self.write)?;
        // Checked before the list is folded: a write list of `/` is non-empty even though
        // normalisation folds it to the empty "all" spelling.
        if self.read_only && !self.write.is_empty() {
            return Err(Error::invalid(
                "files: read_only and write are mutually exclusive",
            ));
        }
        if !read.is_empty() && write.is_empty() && !self.read_only {
            // The combination an author reaches for by omission and never means:
            // it lets a session that may look at one subtree write anywhere.
            return Err(Error::invalid(
                "files: read is narrowed but write is unrestricted; declare write or read_only",
            ));
        }
        // An empty read list means all, so every write root is covered by it. Both lists are
        // normalized (sorted and deduplicated), so finding a covering root is a binary search over
        // the component ancestors rather than a scan of every read root for every write root.
        if !read.is_empty() {
            for root in &write {
                if !covered_by_sorted(&read, root) {
                    return Err(Error::invalid(format!(
                        "files: {root:?} is writable but not readable; write must be a subset of read"
                    )));
                }
            }
        }
        Ok(Self {
            read,
            write,
            read_only: self.read_only,
        })
    }

    /// Whether `next` grants no more than `self` does.
    ///
    /// Three axes, and turning writes off does **not** license widening reads: a
    /// read-only policy that says "read everything" is wider than one that reads
    /// a subtree, whichever way the write axis moved.
    #[must_use]
    pub fn narrows_to(&self, next: &Self) -> bool {
        let reads_no_more = subset_or_all(&self.read, &next.read);
        let writes_no_more = if next.read_only {
            true
        } else {
            !self.read_only && subset_or_all(&self.write, &next.write)
        };
        let stays_read_only = !self.read_only || next.read_only;
        reads_no_more && writes_no_more && stays_read_only
    }
}

fn normalize_roots(roots: &[String]) -> Result<Vec<String>> {
    // Every root is validated and cleaned before `/` folds the list, so a malformed root after it
    // is still refused rather than hidden by the early return.
    let mut cleaned: Vec<String> = Vec::with_capacity(roots.len());
    let mut everything = false;
    for root in roots {
        if !root.starts_with('/') {
            return Err(Error::invalid(format!(
                "a root must be absolute, got {root:?}"
            )));
        }
        let path = clean(root);
        everything |= path == "/";
        cleaned.push(path);
    }
    if everything {
        // A filesystem root folds the whole list: everything is covered.
        return Ok(Vec::new());
    }
    // Sorting puts a parent before every descendant, so a root that covers a later path is already
    // in the set. The set itself is ordered and keyed by exact spelling, so duplicates collapse and
    // the output is sorted without a second pass.
    cleaned.sort_unstable();
    let mut out: BTreeSet<String> = BTreeSet::new();
    for path in cleaned {
        if !covered(|candidate| out.contains(candidate), &path) {
            out.insert(path);
        }
    }
    Ok(out.into_iter().collect())
}

/// Whether `path` is one of a set's roots or lies under one on a `/` boundary.
///
/// The closure answers exact membership, so the same rule serves a `BTreeSet` being built and the
/// sorted `read` list a write root is checked against. A parent covers only a whole component, never
/// a name that merely starts with its bytes: `/srv` covers `/srv/a` and never `/srv-a`.
fn covered(contains: impl Fn(&str) -> bool, path: &str) -> bool {
    contains(path)
        || path
            .match_indices('/')
            .any(|(index, _)| index > 0 && contains(&path[..index]))
}

/// Whether one of the sorted, normalized `roots` covers `path`.
fn covered_by_sorted(roots: &[String], path: &str) -> bool {
    covered(
        |candidate| {
            roots
                .binary_search_by(|root| root.as_str().cmp(candidate))
                .is_ok()
        },
        path,
    )
}

/// Lexically clean an absolute path, resolving `.` and `..` components.
pub(in crate::sandbox) fn clean(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for segment in path.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        "/".to_owned()
    } else {
        format!("/{}", parts.join("/"))
    }
}

/// Subset semantics where an empty list means "all".
pub(super) fn subset_or_all(allowed: &[String], narrower: &[String]) -> bool {
    if narrower.is_empty() && !allowed.is_empty() {
        // An absent list means everything, so it is not a subset of a list.
        return false;
    }
    if allowed.is_empty() {
        return true;
    }
    let mut sorted: Vec<&str> = allowed.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    narrower
        .iter()
        .all(|item| sorted.binary_search(&item.as_str()).is_ok())
}
