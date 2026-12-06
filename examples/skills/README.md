# skills

Read a directory of skills and print what a catalogue carries.

```sh
cargo run --example skills --features skill-directory
```

The two fixtures under `skills/` are real `SKILL.md` files: YAML frontmatter with a name and a
description, then a body. The example opens the root with `Directory::open`, prints the catalogue —
name, description, and where each body lives — then prints every warning the reader accepted the
catalogue with, and finally reads one `SKILL.md` and prints it. That file is the only door to the
body: `Skill` carries where it lives, not its text.

## What a reader is meant to copy from it

**A skill is data.** Opening the root parses the frontmatter and nothing else. The body is bytes in a
file, and this crate never holds it, compiles it, or runs it: the catalogue says where it lives and
the caller reads it through whatever file capability it has. A deployment can then add an instruction
by adding a directory, which is the point of the layout.

**The snapshot is taken once.** `Directory::open` is the only call that touches the filesystem. The
catalogue it returns is what a prompt renders on every turn, and asking it afterwards costs no IO. A
skill added later is not in it; open the root again.

**A warning is not an error.** A frontmatter name that disagrees with its directory still loads,
because real skills do that and refusing them would drop instructions that work. The warning says
which file and what disagrees, so a caller can show it or fix it. A `SKILL.md` that cannot be parsed
is an error rather than a warning, because it claims to be a skill and skipping it would leave an
agent wondering why one it was told about never appears.

The root is resolved against the working directory when the catalogue is opened. This example uses
`env!("CARGO_MANIFEST_DIR")` only so the fixture path is independent of where the process started;
an application reads its root from its own configuration.
