---
name: review
description: Check a diff against the house rules before a commit.
---

# Review

Read the diff, then check it in this order:

1. Does every changed function state what it does, or is the change obvious from its name?
2. Is a new failure a `Result` the caller must handle, or content a model must read? Say which.
3. Could a public item be reached without its documentation?

Report one finding per line, with the file and line. A clean diff gets one line saying so, not a
paragraph.
