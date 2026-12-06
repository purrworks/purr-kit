//! Read a directory of `SKILL.md` files and show what a skill is: data.
//!
//! Run with `cargo run --example skills --features skill-directory`. The root is the fixture
//! directory beside this file, so the example runs from anywhere in the repository.

use std::path::PathBuf;

use purr_kit::skill::index::Directory;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/skills/skills");

    // Reading happens here, once. Everything printed below is the snapshot this call returned, and
    // asking it a question afterwards touches no files, which is why a prompt can render it per turn.
    let catalogue = Directory::open(&root)?;

    println!(
        "catalogue: {} skill(s) read from {}",
        catalogue.skills().len(),
        root.display()
    );
    for skill in catalogue.skills() {
        println!("  {}: {}", skill.name, skill.description);
        println!("    directory: {}", skill.directory);
        println!("    entry: {}", skill.entry());
    }

    // A warning is a skill that loaded. Nothing here produced one, and the count says so rather
    // than leaving the reader to guess whether the list was printed.
    println!("warnings: {}", catalogue.warnings().len());
    for warning in catalogue.warnings() {
        println!("  {}: {}", warning.about, warning.message);
    }

    // The body is bytes in the file tree, not something this crate holds or ran. A caller reads it
    // through the door its own file capability provides, which is why the catalogue only says where
    // it lives.
    let first = catalogue
        .skills()
        .first()
        .ok_or("the fixture directory holds no skills")?;
    let source = std::fs::read_to_string(first.entry())?;
    println!("{} ({} bytes):", first.entry(), source.len());
    println!("{source}");

    println!(
        "nothing above was compiled or executed: a skill is a directory of text, and the body is read by the caller."
    );
    Ok(())
}
