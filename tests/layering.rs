//! A module names only what sits below it.
//!
//! `AGENTS.md` states the graph and `docs/architecture.md` argues for it, but a sentence in a
//! document is a preference until something fails. The rule is about the crate, not about one
//! function, so it is checked here: every `crate::<module>` reference under `src/` is read, and an
//! edge the design forbids goes red with the file and line that made it.
//!
//! Test code inside a module is scanned too. A unit test that reached for a module above its own
//! would be a layering violation with a test-shaped excuse, and the fix — moving the test to the
//! module that owns the behaviour — is the one this rule exists to force.

#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Every `.rs` file under `src/`, in a stable order.
fn sources() -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut queue = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
    while let Some(directory) = queue.pop() {
        for entry in std::fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                queue.push(path);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// The top-level module a file belongs to, or `None` for the crate root.
fn module_of(path: &Path) -> Option<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let relative = path.strip_prefix(root).unwrap();
    let mut components = relative.components();
    let first = components
        .next()?
        .as_os_str()
        .to_string_lossy()
        .into_owned();
    if components.next().is_some() {
        // A directory: its name is the module, whatever the file inside is called.
        Some(first)
    } else {
        // A file directly under `src/`: `lib.rs` is the crate root, the rest are modules there.
        let name = first.strip_suffix(".rs").unwrap_or(&first).to_owned();
        (name != "lib").then_some(name)
    }
}

/// What a module may not name.
///
/// Each row is a rule with a reason, not a snapshot of today's imports: a new module that may not
/// name `tool` is a design decision, and adding it here is how the next change hears about it.
fn may_not_name(module: &str) -> &'static [&'static str] {
    match module {
        // The bottom of the error vocabulary. It names no message, mechanism or ranker: every layer
        // above carries an Error, and an edge back up would make the value layer depend on its users.
        "error" => &["inference", "message", "sandbox", "search", "skill", "tool"],
        // The bottom of the value layer. Naming any mechanism here is where a cycle starts: the
        // mechanism needs a message, and the message would need the mechanism.
        "message" => &["inference", "sandbox", "skill", "tool"],
        // A driver answers a model call. A tool may call a model, so naming `tool` from here would
        // make the two depend on each other; the other two are mechanisms this layer never sees.
        "inference" => &["sandbox", "skill", "tool"],
        // A boundary binds a process. It does not know what a tool is, and a tool that runs a
        // process does know a boundary — the arrow points one way.
        "sandbox" => &["inference", "skill", "tool"],
        // Instructions do not know where they are mounted or what runs them.
        "skill" => &["inference", "sandbox", "tool"],
        // It ranks text and knows nothing about what the text describes.
        "search" => &[
            "error",
            "inference",
            "message",
            "sandbox",
            "skill",
            "tool",
            "tracing",
        ],
        _ => &[],
    }
}

#[test]
fn a_module_names_only_what_sits_below_it() {
    let files = sources();
    // A scanner that read nothing would pass for the wrong reason, and this test deletes a rule if
    // it does: the scan is the whole subject.
    assert!(
        files.len() > 20,
        "found only {} source files under src/, so the scan read nothing",
        files.len()
    );

    let mut edges: BTreeSet<(String, String)> = BTreeSet::new();
    let mut violations = Vec::new();
    for path in &files {
        let Some(module) = module_of(path) else {
            continue;
        };
        let source = std::fs::read_to_string(path).unwrap();
        scan_source(
            &module,
            &path.display().to_string(),
            &source,
            &mut edges,
            &mut violations,
        );
    }

    // The scan is only worth its green if it saw the edges every build has. These two are the
    // lowest ones in the graph, so a scanner that missed them missed everything.
    assert!(
        edges.contains(&("inference".to_owned(), "message".to_owned())),
        "the scan did not see `inference` naming `message`; parsed {:?}",
        edges
    );
    assert!(
        edges.contains(&("inference".to_owned(), "search".to_owned())),
        "the scan did not see `inference` naming `search`; parsed {:?}",
        edges
    );
    assert!(
        edges.contains(&("tool".to_owned(), "message".to_owned())),
        "the scan did not see `tool` naming `message`; parsed {:?}",
        edges
    );
    assert!(
        violations.is_empty(),
        "a module names only what sits below it:\n{}",
        violations.join("\n")
    );
}

/// Scan one source file into edges and violations.
fn scan_source(
    module: &str,
    label: &str,
    source: &str,
    edges: &mut BTreeSet<(String, String)>,
    violations: &mut Vec<String>,
) {
    for mention in modules_named(source) {
        if mention.module == module {
            continue;
        }
        edges.insert((module.to_owned(), mention.module.clone()));
        if may_not_name(module).contains(&mention.module.as_str()) {
            violations.push(format!(
                "{label}:{}: `{module}` names `{}`",
                mention.line, mention.module
            ));
        }
    }
}

#[test]
fn a_braced_import_names_every_module_in_the_group() {
    let source = concat!(
        "use crate::{Message, message::PartKind, tool::{Binding, Tool}};\n",
        "use crate::{\n",
        "    sandbox::{Confine, Enforce},\n",
        "    search::Bm25,\n",
        "};\n",
        "// crate::tool::IgnoredInComment\n",
    );
    let mentions = modules_named(source);
    let names: Vec<&str> = mentions
        .iter()
        .map(|mention| mention.module.as_str())
        .collect();
    assert_eq!(
        names,
        ["Message", "message", "tool", "sandbox", "search"],
        "every first segment of a group is named, including nested braces and multi-line groups"
    );
}

#[test]
fn a_grouped_import_in_a_forbidden_module_is_a_violation() {
    let mut edges = BTreeSet::new();
    let mut violations = Vec::new();
    scan_source(
        "inference",
        "fixture.rs",
        "use crate::{message::PartKind, tool::Tool};\n",
        &mut edges,
        &mut violations,
    );
    assert!(
        edges.contains(&("inference".to_owned(), "message".to_owned())),
        "the scan saw {edges:?}"
    );
    assert!(
        edges.contains(&("inference".to_owned(), "tool".to_owned())),
        "the scan saw {edges:?}"
    );
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert!(
        violations[0].contains("fixture.rs:1")
            && violations[0].contains("`inference` names `tool`"),
        "{}",
        violations[0]
    );
}

#[test]
fn an_attribute_does_not_hide_a_forbidden_import() {
    let mut edges = BTreeSet::new();
    let mut violations = Vec::new();
    scan_source(
        "inference",
        "fixture.rs",
        "use crate::{\n    #[cfg(feature = \"tool\")]\n    tool::Tool,\n    message::Part,\n};\n",
        &mut edges,
        &mut violations,
    );
    assert!(
        edges.contains(&("inference".to_owned(), "tool".to_owned())),
        "the path after the attribute was swallowed: {edges:?}"
    );
    assert!(
        edges.contains(&("inference".to_owned(), "message".to_owned())),
        "the sibling import was swallowed: {edges:?}"
    );
    assert!(
        !edges.contains(&("inference".to_owned(), "cfg".to_owned())),
        "the attribute's first identifier was read as a module: {edges:?}"
    );
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert!(
        violations[0].contains("fixture.rs:3")
            && violations[0].contains("`inference` names `tool`"),
        "{}",
        violations[0]
    );
}

#[test]
fn an_attribute_with_nested_delimiters_strings_and_comments_is_balanced() {
    let mut edges = BTreeSet::new();
    let mut violations = Vec::new();
    scan_source(
        "inference",
        "fixture.rs",
        "use crate::{\n    #[cfg(any(all(feature = \"a]\", not(feature = \"b\")), /* ] */ feature = r#\"]\"#))]\n    tool::Tool,\n};\n",
        &mut edges,
        &mut violations,
    );
    assert!(
        edges.contains(&("inference".to_owned(), "tool".to_owned())),
        "the attributed path was not read after the balanced attribute: {edges:?}"
    );
    assert!(
        !edges.contains(&("inference".to_owned(), "cfg".to_owned())),
        "the attribute leaked a module edge: {edges:?}"
    );
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert!(
        violations[0].contains("`inference` names `tool`"),
        "{}",
        violations[0]
    );
}

/// One module name a source mentions, and where it appeared.
struct Mention {
    line: usize,
    module: String,
}

/// Every `crate::<module>` or `use crate::{…}` first segment a source names, in order.
///
/// rustfmt keeps grouped imports as one braced tree; a scanner that only read the identifier after
/// `crate::` would see an empty name for the brace and miss every module inside it.
fn modules_named(source: &str) -> Vec<Mention> {
    let mut scanner = Scanner {
        bytes: source.as_bytes(),
        pos: 0,
        line: 1,
        at_line_prefix: true,
    };
    let mut named = Vec::new();
    while let Some(byte) = scanner.peek() {
        if scanner.at_line_prefix {
            if byte.is_ascii_whitespace() {
                scanner.bump();
                continue;
            }
            if byte == b'/' && scanner.bytes.get(scanner.pos + 1) == Some(&b'/') {
                scanner.skip_line_comment();
                continue;
            }
        }
        if scanner.starts_with("crate::") {
            let line = scanner.line;
            scanner.pos += "crate::".len();
            scanner.at_line_prefix = false;
            scanner.skip_spaces();
            if scanner.peek() == Some(b'{') {
                scanner.bump();
                scanner.parse_group(&mut named);
            } else if let Some(module) = scanner.parse_ident() {
                named.push(Mention { line, module });
            }
            continue;
        }
        scanner.bump();
    }
    named
}

/// A tiny lexer for the import shapes the layering rule reads.
struct Scanner<'a> {
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    at_line_prefix: bool,
}

impl Scanner<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn starts_with(&self, text: &str) -> bool {
        self.bytes[self.pos..].starts_with(text.as_bytes())
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.pos += 1;
        if byte == b'\n' {
            self.line += 1;
            self.at_line_prefix = true;
        } else if self.at_line_prefix && !byte.is_ascii_whitespace() {
            self.at_line_prefix = false;
        }
        Some(byte)
    }

    fn skip_line_comment(&mut self) {
        while let Some(byte) = self.bump() {
            if byte == b'\n' {
                break;
            }
        }
    }

    fn skip_block_comment(&mut self) {
        // Rust block comments nest, so a comment inside a comment must not end the outer one early.
        self.bump();
        self.bump();
        let mut depth = 1usize;
        while let Some(byte) = self.bump() {
            if byte == b'/' && self.peek() == Some(b'*') {
                self.bump();
                depth += 1;
            } else if byte == b'*' && self.peek() == Some(b'/') {
                self.bump();
                depth -= 1;
                if depth == 0 {
                    return;
                }
            }
        }
    }

    /// Skip a balanced outer attribute `#[...]`, including nested brackets, strings and comments.
    fn skip_attribute(&mut self) {
        if self.peek() != Some(b'#') {
            return;
        }
        self.bump();
        self.skip_group_trivia();
        if self.peek() == Some(b'!') {
            self.bump();
            self.skip_group_trivia();
        }
        if self.peek() != Some(b'[') {
            return;
        }
        self.bump();
        let mut depth = 1usize;
        while let Some(byte) = self.peek() {
            match byte {
                b'[' => {
                    depth += 1;
                    self.bump();
                }
                b']' => {
                    self.bump();
                    depth -= 1;
                    if depth == 0 {
                        return;
                    }
                }
                b'"' => self.skip_string(),
                b'\'' => self.skip_char_literal(),
                b'/' if self.bytes.get(self.pos + 1) == Some(&b'/') => self.skip_line_comment(),
                b'/' if self.bytes.get(self.pos + 1) == Some(&b'*') => self.skip_block_comment(),
                _ => {
                    if let Some(hashes) = self.raw_string_start() {
                        self.skip_raw_string(hashes);
                    } else {
                        self.bump();
                    }
                }
            }
        }
    }

    fn skip_string(&mut self) {
        self.bump();
        while let Some(byte) = self.bump() {
            if byte == b'\\' {
                self.bump();
            } else if byte == b'"' {
                return;
            }
        }
    }

    fn skip_char_literal(&mut self) {
        self.bump();
        if self.peek() == Some(b'\\') {
            self.bump();
            if self.peek().is_some() {
                self.bump();
            }
        } else if self.peek().is_some() {
            self.bump();
        }
        if self.peek() == Some(b'\'') {
            self.bump();
        }
    }

    /// The hash count of a raw string starting here, when one does.
    fn raw_string_start(&self) -> Option<usize> {
        let mut offset = 0usize;
        if self.bytes.get(self.pos) == Some(&b'b') {
            offset += 1;
        }
        if self.bytes.get(self.pos + offset) != Some(&b'r') {
            return None;
        }
        offset += 1;
        let mut hashes = 0usize;
        while self.bytes.get(self.pos + offset) == Some(&b'#') {
            hashes += 1;
            offset += 1;
        }
        (self.bytes.get(self.pos + offset) == Some(&b'"')).then_some(hashes)
    }

    fn skip_raw_string(&mut self, hashes: usize) {
        while let Some(byte) = self.bump() {
            if byte == b'"' {
                break;
            }
        }
        loop {
            let Some(byte) = self.bump() else {
                return;
            };
            if byte == b'"' {
                let mut matched = 0usize;
                while matched < hashes && self.peek() == Some(b'#') {
                    self.bump();
                    matched += 1;
                }
                if matched == hashes {
                    return;
                }
            }
        }
    }

    fn skip_spaces(&mut self) {
        while self.peek().is_some_and(|byte| byte.is_ascii_whitespace()) {
            self.bump();
        }
    }

    fn skip_group_trivia(&mut self) {
        loop {
            match self.peek() {
                Some(byte) if byte.is_ascii_whitespace() => {
                    self.bump();
                }
                Some(b'/') if self.bytes.get(self.pos + 1) == Some(&b'/') => {
                    self.skip_line_comment();
                }
                Some(b'/') if self.bytes.get(self.pos + 1) == Some(&b'*') => {
                    self.skip_block_comment();
                }
                _ => break,
            }
        }
    }

    fn parse_ident(&mut self) -> Option<String> {
        let mut ident = String::new();
        while let Some(byte) = self.peek() {
            if byte.is_ascii_alphanumeric() || byte == b'_' {
                ident.push(char::from(byte));
                self.bump();
            } else {
                break;
            }
        }
        (!ident.is_empty()).then_some(ident)
    }

    fn parse_group(&mut self, named: &mut Vec<Mention>) {
        loop {
            self.skip_group_trivia();
            let Some(byte) = self.peek() else {
                return;
            };
            if byte == b'}' {
                self.bump();
                return;
            }
            if byte == b',' {
                self.bump();
                continue;
            }
            if byte == b'{' {
                self.bump();
                self.parse_group(named);
                continue;
            }
            if byte == b'#' {
                self.skip_attribute();
                continue;
            }
            let line = self.line;
            let Some(first) = self.parse_ident() else {
                self.bump();
                continue;
            };
            named.push(Mention {
                line,
                module: first,
            });
            let mut depth = 0usize;
            loop {
                self.skip_group_trivia();
                let Some(byte) = self.peek() else {
                    return;
                };
                match byte {
                    b'{' => {
                        depth += 1;
                        self.bump();
                    }
                    b'}' => {
                        if depth == 0 {
                            break;
                        }
                        depth -= 1;
                        self.bump();
                    }
                    b',' if depth == 0 => {
                        self.bump();
                        break;
                    }
                    _ => {
                        self.bump();
                    }
                }
            }
        }
    }
}
