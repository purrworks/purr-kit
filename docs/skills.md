# Skills and the catalogue

<p align="center">
  <a href="skills.md">English</a> ·
  <a href="CN/skills.md">简体中文</a>
</p>

What a skill is, how a catalogue reads one, how it ranks a question, and what a refresh
and a warning promise.

## Skills

A skill is a directory whose entry point is `SKILL.md`, as the published Agent Skills specification
defines it. `purr-kit` carries the catalogue entry — `name`, `description`, `directory`, and the optional
`license`, `compatibility` and `metadata` — and computes the two paths a caller needs:
`entry()`, and `resource(relative)` for anything bundled beside the body.

Reading a root is the expensive half of a scan — about eighteen microseconds of syscalls per skill,
against a few hundred bytes of content — and the reads are independent, so at sixty-four skills or
more they are spread across four threads. Below that the threads cost more than they save, and the
answers are identical either way, including which error is reported first.

The core does not read `SKILL.md` and does not parse it: parsing frontmatter would make the three
dependencies the core always has include a YAML parser, for a file the caller already has. The
parsing lives in `skill/index/`, behind `skill-directory` — the row is in
[the dependency table](architecture.md#dependencies). A skill names the two paths a body and its
resources live at, and whatever reads them — a file capability the application provides, a sandbox's
file boundary, an object store — reads them under its own rules. This crate contributes the paths
and the entry that resolves a resource, not the access.

A catalogue is a thing you ask questions of: `SkillIndex::search` takes a `Query` — the text, and how many
to return at most, and how many to skip — and `list` is the same question with neither. The page size is
part of the question rather than a truncation after it, because a store that ranks by similarity cannot
stop early if it learns how many are wanted only after scoring everything. Both methods are async so a
genuinely remote store can await its own I/O: an implementation owns its timeouts and retries, and the
trait creates no runtime, thread or background task. The local snapshot stays synchronous — `Query`,
`Document` and `Bm25` do no I/O, and `Directory::skills` and `Live::snapshot` keep synchronous access —
while `Directory` and `Live` answer their `SkillIndex` methods from the snapshot they already hold.
`Sources` awaits its sources in order and keeps first-source precedence, paging and whole-query
failure.

What the text _is_ stays the storage's business: one store matches a substring, another splits on spaces
and ranks by BM25, a third embeds it and compares vectors. That is why several keywords need no parameter
here — a query is text, and what to do with it is the thing the trait is a seam to.

The directory index ranks, through `search::Bm25`. Okapi BM25 over two fields, with the name weighted
three times the description, because a skill is reached by its name and the description is read
second. Each field takes the highest-frequency matching term for a query term (ties by smaller term
text) and applies the prefix weight to that choice, so an exact hit of equal frequency outranks a
prefix and a document cannot climb by prefixing several indexed terms at once. CJK is
indexed as single characters plus adjacent pairs: those scripts have no spaces, and a pair is the
smallest unit that carries meaning without a segmentation dictionary. A document matching nothing is
absent rather than last, and equal scores keep catalogue order, so the same question twice cannot
reorder a page. Nothing here is a knob; a caller wanting a different ranking wants a different index.

A name that disagrees with its directory is a **warning**, not a failure. The specification says they
match, third-party skills break it often enough that refusing them would refuse skills that work, so the
name from the frontmatter is kept — it is the one a model sees — and `Directory::warnings` reports the
disagreement, in a stable order of its own — sorted by path, which is not the same order the skills
come in, because a warning exists precisely when a name and a directory disagree. A reader that turns it into a failure refuses
working skills; a reader that drops it makes the oddity invisible.

A running application needs its catalogue to follow the filesystem, and the schedule is the caller's:
`Live` answers _how_ to refresh, not _when_. `refresh()` rebuilds outside the lock and swaps the snapshot
in whole, so a search already running never waits for a disk or a comparison — the next read waits for
moving an `Arc`. Concurrent refreshes are serialized at the swap, and a build that started earlier
cannot replace a snapshot from a later build that already landed.
It reports the added, changed and removed names, because a prompt that carries the catalogue is a cache
key and "something changed" does not say whether the prompt is now wrong. Warnings come from the new
snapshot rather than accumulating, so a warning about a skill that has since been fixed does not outlive
it. A refresh that fails keeps the previous catalogue serving: an agent whose skills failed to re-read is
degraded, one whose skills vanished because a file was half-written is broken.

What is deliberately absent is the watcher. inotify, FSEvents, a signal, a timer or a check before each
turn are policies of an application, and a library that owned the thread would be owning a runtime.

A deployment keeps instructions in more than one place — one directory shipped with the application,
one beside the project, one the user maintains — so `Sources` reads several in the order given and the
first to offer a name keeps it. Order is the policy: overriding one shipped skill is a matter of
listing a directory first, not of deleting a file, and the entry that won still carries its own
directory, so which copy is active is answerable from the catalogue itself. Every source is asked even
when an earlier one filled the page, so a failure in a later source still fails the query.

A prompt renders the name and description of every skill on every turn, so a caller asks once and
holds the answer: the per-turn path is a slice it already has, not a query. And a query that cannot be
answered is `Err`, not an empty list — a mount that is missing and a catalogue that is empty are
different answers, and an index that swallowed the first would present it as the second.

An implementation of that seam parses the frontmatter, because it is the only thing that can fill in a
`name` and a `description` from a file. That parsing lives in `skill/index/`, behind a feature, where
the crate may name a YAML parser — the same rule as a driver naming an HTTP client. Metadata scalars
become canonical text because `SkillMeta::metadata` is a string map: `2.10` becomes `2.1` and `True`
becomes `true`, while a nested list or map is refused rather than flattened. A path that is not valid
UTF-8 is refused naming `directory` instead of being reported through a lossy path.
