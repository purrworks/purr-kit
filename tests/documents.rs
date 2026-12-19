//! The documents describe this manifest.
//!
//! A `[features]` block in `docs/architecture.md` is a copy of a manifest entry, and a feature table
//! in `README.md` is the same list again. Both were stale for weeks — a sandbox host missing the
//! HTTP stack it had grown, and a count that said eight over a list of nine — and no gate noticed,
//! because nothing read them. A copy nobody checks is a claim that rots.
//!
//! Three comparisons, all against `Cargo.toml`:
//!
//! 1. every `[features]` snippet, in both languages, entry by entry;
//! 2. every feature-table row in both READMEs, by name;
//! 3. every `cargo run --example …` a README prints, against the example targets and their features.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(path: &str) -> String {
    std::fs::read_to_string(root().join(path)).unwrap()
}

/// The package version the quick-start dependency must name.
fn manifest_version() -> String {
    for line in read("Cargo.toml").lines() {
        if let Some(version) = line
            .trim()
            .strip_prefix("version = \"")
            .and_then(|version| version.strip_suffix('"'))
        {
            assert!(!version.is_empty(), "Cargo.toml has an empty version");
            return version.to_owned();
        }
    }
    panic!("Cargo.toml names no package version")
}

/// The manifest's `[features]`, as feature → the flags it enables.
fn manifest_features() -> BTreeMap<String, BTreeSet<String>> {
    let source = read("Cargo.toml");
    features_in(&source, "Cargo.toml")
}

/// The `[features]` entries of a TOML document, parsed by hand.
///
/// A TOML dependency for a test whose subject is a copy of four lines would be a dependency the
/// library has to justify; the entries that matter are one array each, possibly wrapped.
fn features_in(source: &str, what: &str) -> BTreeMap<String, BTreeSet<String>> {
    let mut features = BTreeMap::new();
    let mut inside = false;
    let mut current: Option<(String, String)> = None;
    for line in source.lines() {
        let trimmed = line.trim();
        if line.starts_with('[') {
            if inside {
                break;
            }
            inside = trimmed == "[features]";
            continue;
        }
        if !inside || trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let open = current
            .as_ref()
            .is_some_and(|(_, body)| body.matches('[').count() != body.matches(']').count());
        if line.starts_with(char::is_whitespace) || open {
            if let Some((_, body)) = current.as_mut() {
                body.push(' ');
                body.push_str(trimmed);
            }
            continue;
        }
        if let Some((name, body)) = current.take() {
            features.insert(name, flags(&body));
        }
        if let Some((name, body)) = trimmed.split_once('=') {
            current = Some((name.trim().to_owned(), body.trim().to_owned()));
        }
    }
    if let Some((name, body)) = current {
        features.insert(name, flags(&body));
    }
    assert!(
        !features.is_empty(),
        "parsed no `[features]` entry out of {what}"
    );
    features
}

/// The quoted strings of one array, which for a feature are the flags it turns on.
fn flags(body: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut rest = body;
    while let Some(start) = rest.find('"') {
        rest = &rest[start + 1..];
        let Some(end) = rest.find('"') else { break };
        found.insert(rest[..end].to_owned());
        rest = &rest[end + 1..];
    }
    found
}

/// The TOML block a document carries as its `[features]` copy, if it has one.
fn documented_features(path: &str) -> Option<BTreeMap<String, BTreeSet<String>>> {
    let source = read(path);
    let start = source.find("```toml")?;
    let body_start = start + "```toml".len();
    let end = body_start + source[body_start..].find("```")?;
    let block = &source[body_start..end];
    block
        .contains("[features]")
        .then(|| features_in(block, path))
}

#[test]
fn every_documented_feature_list_matches_the_manifest() {
    let manifest = manifest_features();
    for path in ["docs/architecture.md", "docs/CN/architecture.md"] {
        let documented = documented_features(path)
            .unwrap_or_else(|| panic!("{path} has no `[features]` TOML block"));
        assert_eq!(
            documented, manifest,
            "{path} describes a different feature set than Cargo.toml"
        );
    }
}

/// The first backticked name of every row of a `| Feature | …` table.
fn table_features(path: &str) -> BTreeSet<String> {
    let source = read(path);
    let mut rows = BTreeSet::new();
    let mut inside = false;
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("| Feature") {
            inside = true;
            continue;
        }
        if !inside {
            continue;
        }
        if !trimmed.starts_with('|') {
            inside = false;
            continue;
        }
        // The separator row is pipes and dashes only.
        if trimmed.chars().all(|c| matches!(c, '|' | '-' | ' ' | ':')) {
            continue;
        }
        let cell = trimmed.split('|').nth(1).unwrap_or("").trim();
        let name = cell.trim_matches('`');
        assert!(
            cell.starts_with('`') && cell.ends_with('`') && !name.contains('`'),
            "{path} has a feature row whose first cell is not one code span: {cell:?}"
        );
        rows.insert(name.to_owned());
    }
    assert!(
        rows.len() > 5,
        "{path}: found only {} feature rows, so the table was not read",
        rows.len()
    );
    rows
}

#[test]
fn every_readme_feature_table_matches_the_manifest() {
    let expected: BTreeSet<String> = manifest_features()
        .into_keys()
        .filter(|name| name != "default")
        .collect();
    assert!(
        expected.len() > 5,
        "expected more than five features in the manifest, found {expected:?}"
    );
    for path in ["README.md", "README_CN.md"] {
        let documented = table_features(path);
        assert_eq!(
            documented, expected,
            "{path}'s feature table and Cargo.toml disagree"
        );
    }
}

/// Every example target the manifest declares, with the features it requires.
fn example_targets() -> BTreeMap<String, BTreeSet<String>> {
    let source = read("Cargo.toml");
    let mut targets = BTreeMap::new();
    let mut inside = false;
    let mut name: Option<String> = None;
    let mut required = BTreeSet::new();
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("[[example]]") {
            if let Some(previous) = name.take() {
                targets.insert(previous, std::mem::take(&mut required));
            }
            inside = true;
            continue;
        }
        if !inside {
            continue;
        }
        if trimmed.starts_with('[') {
            if let Some(previous) = name.take() {
                targets.insert(previous, std::mem::take(&mut required));
            }
            inside = false;
            continue;
        }
        if let Some(value) = trimmed.strip_prefix("name = ") {
            name = Some(value.trim_matches('"').to_owned());
        } else if let Some(value) = trimmed.strip_prefix("required-features = ") {
            required = flags(value);
        }
    }
    if let Some(previous) = name {
        targets.insert(previous, required);
    }
    assert!(
        targets.len() > 3,
        "parsed only {} example targets from Cargo.toml",
        targets.len()
    );
    targets
}

#[test]
fn every_quick_start_names_the_manifest_version() {
    let version = manifest_version();
    let dependency = format!("purr-kit = {{ version = \"{version}\"");
    for path in ["README.md", "README_CN.md"] {
        let document = read(path);
        assert!(
            document.contains("## Quick start") || document.contains("## 快速开始"),
            "{path} has no quick start"
        );
        assert!(
            document.contains(&dependency),
            "{path}'s quick start does not name crate version {version}"
        );
        assert!(
            document.contains(&format!("`{version}`")),
            "{path}'s status does not name crate version {version}"
        );
    }
}

/// Every `cargo run --example <name> [--features …]` a README prints.
fn documented_commands(path: &str) -> Vec<(String, BTreeSet<String>)> {
    let source = read(path);
    let mut commands = Vec::new();
    let marker = "cargo run --example ";
    let mut rest = source.as_str();
    while let Some(index) = rest.find(marker) {
        rest = &rest[index + marker.len()..];
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
            .collect();
        // The command ends at the backtick that closes the code span it is written in.
        let arguments = rest[name.len()..].split('`').next().unwrap_or("");
        let mut features = BTreeSet::new();
        if let Some(start) = arguments.find("--features ") {
            for flag in arguments[start + "--features ".len()..].split(',') {
                let flag = flag.trim();
                if !flag.is_empty() {
                    features.insert(flag.to_owned());
                }
            }
        }
        commands.push((name, features));
    }
    commands
}

#[test]
fn every_documented_example_command_names_a_target_the_manifest_has() {
    let targets = example_targets();
    let features: BTreeSet<String> = manifest_features().into_keys().collect();
    let mut checked = 0;
    for path in ["README.md", "README_CN.md"] {
        let commands = documented_commands(path);
        assert!(
            commands.len() > 3,
            "{path}: found only {} example commands, so the table was not read",
            commands.len()
        );
        for (name, required) in commands {
            checked += 1;
            let declared = targets.get(&name).unwrap_or_else(|| {
                panic!("{path} runs `--example {name}`, which Cargo.toml does not declare")
            });
            for flag in &required {
                assert!(
                    features.contains(flag),
                    "{path} runs `--example {name}` with unknown feature {flag}"
                );
                assert!(
                    declared.contains(flag),
                    "{path} runs `--example {name}` with {flag}, but the target does not require it"
                );
            }
            let missing: BTreeSet<String> = declared.difference(&required).cloned().collect();
            assert!(
                missing.is_empty(),
                "{path} runs `--example {name}` without required features {missing:?}"
            );
        }
    }
    assert!(checked > 6, "checked only {checked} example commands");
}
