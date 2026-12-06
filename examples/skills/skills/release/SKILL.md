---
name: release
description: Cut a version and write the notes that go with it.
---

# Release

A release is a version, a changelog entry, and a commit, in that order.

1. Read the commits since the last tag and keep the ones a reader of the notes can act on.
2. Write the entry under the new version, in the same shape as the entries above it.
3. Tag the commit, then publish. A tag that points at a commit nobody ran the gate on is a draft.
