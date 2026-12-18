//! The output one process produced, kept in the order the pumps took it.
//!
//! A **bounded** log, because a command can print without limit and a host that kept all of it would
//! be a host whose memory is decided by whatever it runs. The room is fixed when the session starts and
//! the oldest chunk is dropped to make space, which is the scrollback model rather than the terminal's:
//! a tty frees space as it is read, and a cursor log cannot, because a caller may replay from an older
//! position. What that costs is named on the page it affects — [`SessionOutput::dropped_before`] — and
//! only for a caller whose cursor is actually behind, so a reader that keeps up never sees a gap it does
//! not have.

use std::collections::VecDeque;

use crate::sandbox::backend::PAGE_CHUNKS;
use crate::sandbox::{OutputChunk, SessionOutput, SessionStream};

/// How much one read takes off a pipe, and so the largest chunk the log holds.
///
/// A chunk is what a page hands over and what a caller's cursor counts, so this is also the size a
/// coalesced run may reach: a writer that hands over a line at a time must not turn into a chunk a line.
pub(super) const CHUNK_BYTES: usize = 8 * 1024;

/// What the two pumps have taken off the pipes, up to the cap.
pub(super) struct Log {
    /// The chunks still held, oldest first.
    chunks: VecDeque<OutputChunk>,
    /// The sequence number of the first chunk held.
    ///
    /// The sequence of a chunk is no longer its index, because the front is dropped: a page finds its
    /// start by offsetting the cursor against this.
    first_seq: u64,
    /// What the held chunks weigh, so dropping to make room does not have to add them up.
    bytes: usize,
    /// How many bytes may be held.
    ///
    /// In `usize` because that is the unit `trim` and the run bound are arithmetic in: one conversion
    /// when the log is built, rather than one per comparison that could each round a cap differently.
    /// A cap past what this target can address is every byte the host could hold.
    cap: usize,
    /// One past the last chunk handed to a reader.
    ///
    /// A chunk a reader has already been given is closed to growth: the cursor names the chunk, so
    /// bytes appended to one that was handed over would be output no cursor can ask for again. Only
    /// what nobody has read yet is still a run worth joining.
    published: u64,
    /// Streams still writing; zero means the output has finished.
    open: usize,
    /// Whether a cancelled pump stopped before its pipe reached end of file.
    ///
    /// The bytes it drained are kept, but a descendant may still hold the write end, so a page
    /// must not report a clean end of output once every pump has finished.
    truncated: bool,
}

impl Log {
    /// One log for one process, with both output streams still writing.
    pub(super) fn new(cap: u64) -> Self {
        Self {
            chunks: VecDeque::new(),
            first_seq: 0,
            bytes: 0,
            cap: usize::try_from(cap).unwrap_or(usize::MAX),
            published: 0,
            open: 2,
            truncated: false,
        }
    }

    /// Take what one read produced, dropping the oldest while the cap is exceeded.
    ///
    /// What a pump read is only one *read*, not one unit a caller cares about: a writer that emits a
    /// line at a time hands over tens of bytes, and one chunk per line costs a clone per line and a
    /// chunk header per line. So a read that continues the stream the last chunk holds is appended to
    /// it, up to the size one read can produce — the unit a page counts stays bounded, while a chatty
    /// writer stops costing a chunk a line. A chunk a reader has already been given is not a candidate:
    /// it is closed to growth the moment it is published.
    ///
    /// A read arrives as a slice, because a joined read is only copied into the chunk that already
    /// holds its bytes: the one allocation is `to_vec`, on the path that starts a chunk.
    /// Answers what a trim dropped, if it dropped anything: `(dropped, held, cap)` in bytes.
    ///
    /// The three numbers are the whole of what a caller can act on after the window has moved — a page
    /// says where to read from, not that its bytes were ever discarded.
    pub(super) fn push(&mut self, stream: SessionStream, bytes: &[u8]) -> Option<(u64, u64, u64)> {
        let run = self.run_bound();
        if let Some(last) = self.chunks.back_mut()
            && last.stream == stream
            && last.seq >= self.published
            && last.bytes.len().saturating_add(bytes.len()) <= run
        {
            last.bytes.extend_from_slice(bytes);
            self.bytes = self.bytes.saturating_add(bytes.len());
            return self.trim();
        }
        let seq = self.first_seq + self.chunks.len() as u64;
        self.bytes = self.bytes.saturating_add(bytes.len());
        self.chunks.push_back(OutputChunk {
            seq,
            stream,
            bytes: bytes.to_vec(),
        });
        self.trim()
    }

    /// How large a run may grow: the smaller of one read and the cap.
    ///
    /// A run that reached past the cap would be one chunk `trim` could not drop, because the newest
    /// chunk is always kept, so a cap below one read would keep a read's worth instead of filling to
    /// the cap. Taking the smaller of the two keeps a page's unit one read's worth while the cap still
    /// means what it says. A cap below one run therefore keeps about one run, which is what `min` here
    /// says and not a second rule.
    fn run_bound(&self) -> usize {
        CHUNK_BYTES.min(self.cap)
    }

    /// Drop the oldest chunks while the cap is exceeded.
    ///
    /// The newest chunk is kept even when it alone is over the cap: a page has to carry something, and
    /// a chunk that arrived is a fact a caller may already be reading.
    fn trim(&mut self) -> Option<(u64, u64, u64)> {
        let before = self.bytes;
        while self.bytes > self.cap && self.chunks.len() > 1 {
            let Some(dropped) = self.chunks.pop_front() else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(dropped.bytes.len());
            self.first_seq = dropped.seq + 1;
        }
        let dropped = before.saturating_sub(self.bytes);
        (dropped > 0).then_some((dropped as u64, self.bytes as u64, self.cap as u64))
    }

    /// Say that one stream has ended.
    pub(super) fn end_stream(&mut self) {
        self.open = self.open.saturating_sub(1);
    }

    /// Record that a pump was stopped before its pipe reached end of file.
    pub(super) fn mark_truncated(&mut self) {
        self.truncated = true;
    }

    /// How many streams are still writing.
    pub(super) fn open_streams(&self) -> usize {
        self.open
    }

    /// One page of what the pumps have taken so far.
    ///
    /// `eof` is the pipes' answer: both have closed. Whether the *process* has ended is the reader's
    /// question, because a child exits before its pumps have drained what is already in the pipe.
    pub(super) fn page(
        &mut self,
        after_seq: u64,
        max_bytes: usize,
        abandoned: bool,
    ) -> SessionOutput {
        // A cursor behind what is held is answered from the first chunk still here, and the page says
        // what was lost to get there. A cursor that is not behind gets no gap, so a reader keeping up is
        // never told about output it did not miss.
        let dropped_before = (after_seq < self.first_seq).then_some(self.first_seq);
        let start = after_seq.max(self.first_seq);
        let offset = usize::try_from(start - self.first_seq).unwrap_or(usize::MAX);
        let mut chunks: Vec<OutputChunk> = Vec::new();
        let mut taken = 0;
        for chunk in self.chunks.iter().skip(offset) {
            // One chunk always fits, however large it is: a page that carried nothing would read as a
            // session with nothing to say while it is saying something. The chunk bound keeps a page
            // encodable as one answer even when a process alternates streams into many tiny chunks.
            if !chunks.is_empty()
                && (taken + chunk.bytes.len() > max_bytes || chunks.len() >= PAGE_CHUNKS)
            {
                break;
            }
            taken += chunk.bytes.len();
            chunks.push(chunk.clone());
        }
        let next_seq = chunks.last().map_or(start, |chunk| chunk.seq + 1);
        // Whatever this page hands over is read, so it can no longer be grown.
        self.published = self.published.max(next_seq);
        let drained = offset.saturating_add(chunks.len()) >= self.chunks.len();
        // The tail `abandoned` names is after every chunk this log still holds, so only a page that
        // drained them can carry it: naming it earlier would cut off chunks the caller has not read
        // yet. Once drained, the position is `next_seq`, at or after the page's cursor and with no
        // chunk at or after it. A cancellation that never reached EOF names the same tail once all
        // pumps have finished, so a clean `eof` never hides possibly missing output.
        let lost = abandoned || (self.truncated && self.open == 0);
        let tail_lost = (lost && drained).then_some(next_seq);
        SessionOutput {
            next_seq,
            // An abandoned tail ends the output as far as a caller is concerned: the pipes are still
            // open, and nothing that arrives on them will be kept.
            eof: drained && (self.open == 0 || abandoned),
            tail_lost,
            chunks,
            dropped_before,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One pump-sized chunk, and the unit these tests count in.
    const CHUNK: usize = CHUNK_BYTES;

    /// A log filled with `chunks` chunks of `size` bytes, none of them read yet.
    fn filled(cap: u64, size: usize, chunks: usize) -> Log {
        let read = vec![b'x'; size];
        let mut log = Log::new(cap);
        for _ in 0..chunks {
            log.push(SessionStream::Stdout, &read);
        }
        log
    }

    #[test]
    fn what_nobody_has_read_is_joined_until_it_is_one_read_wide() {
        // A writer that hands over a line at a time must not cost a chunk a line: a chunk is what a
        // page counts, and the same output in one chunk is one clone instead of twenty and no header
        // per line.
        let mut log = Log::new(1024);
        for _ in 0..20 {
            log.push(SessionStream::Stdout, &[b'x'; 10]);
        }
        let page = log.page(0, usize::MAX, false);
        assert_eq!(page.chunks.len(), 1, "{page:?}");
        assert_eq!(page.chunks[0].bytes.len(), 200);
        assert_eq!(page.chunks[0].seq, 0);
    }

    #[test]
    fn a_chunk_a_reader_has_been_given_is_never_grown() {
        // The cursor names the chunk, so bytes appended to one already handed over are output no cursor
        // could ask for again: the reader would sit at the next sequence number while the chunk it has
        // read kept growing behind it. Growth stops the moment a page publishes it.
        let mut log = Log::new(1024);
        log.push(SessionStream::Stdout, &[b'x'; 10]);
        let first = log.page(0, usize::MAX, false);
        assert_eq!(first.next_seq, 1, "{first:?}");

        log.push(SessionStream::Stdout, &[b'y'; 10]);
        let second = log.page(1, usize::MAX, false);
        assert_eq!(
            second.chunks.len(),
            1,
            "the read chunk was not appended to: {second:?}"
        );
        assert_eq!(second.chunks[0].seq, 1);
        assert_eq!(second.chunks[0].bytes, vec![b'y'; 10]);
    }

    #[test]
    fn a_stream_change_starts_a_new_chunk() {
        // The two streams are interleaved in one log, so a run of stdout must not swallow the stderr
        // line that came between them.
        let mut log = Log::new(1024);
        log.push(SessionStream::Stdout, &[b'a'; 8]);
        log.push(SessionStream::Stderr, &[b'b'; 8]);
        log.push(SessionStream::Stdout, &[b'c'; 8]);
        let page = log.page(0, usize::MAX, false);
        let streams: Vec<SessionStream> = page.chunks.iter().map(|chunk| chunk.stream).collect();
        assert_eq!(
            streams,
            vec![
                SessionStream::Stdout,
                SessionStream::Stderr,
                SessionStream::Stdout
            ],
            "{page:?}"
        );
    }

    #[test]
    fn a_page_stops_at_the_chunk_bound_and_the_next_page_continues() {
        let mut log = Log::new(1 << 20);
        for index in 0..PAGE_CHUNKS + 5 {
            let stream = if index % 2 == 0 {
                SessionStream::Stdout
            } else {
                SessionStream::Stderr
            };
            log.push(stream, b"x");
        }
        let first = log.page(0, usize::MAX, true);
        assert_eq!(first.chunks.len(), PAGE_CHUNKS, "{first:?}");
        assert_eq!(first.next_seq, PAGE_CHUNKS as u64);
        assert!(!first.eof, "{first:?}");
        assert_eq!(first.tail_lost, None, "{first:?}");
        let second = log.page(first.next_seq, usize::MAX, true);
        assert_eq!(second.chunks.len(), 5, "{second:?}");
        assert_eq!(second.next_seq, (PAGE_CHUNKS + 5) as u64);
        assert!(second.eof, "{second:?}");
        assert_eq!(second.tail_lost, Some((PAGE_CHUNKS + 5) as u64));
    }

    #[test]
    fn a_joined_chunk_stops_at_the_size_one_read_makes() {
        // Joining is bounded so a page's unit stays one read's worth: without that a long run would
        // become one chunk the size of the cap, and every page would clone the whole log.
        let mut log = Log::new(1 << 20);
        for _ in 0..4 {
            log.push(SessionStream::Stdout, &[b'x'; CHUNK / 2]);
        }
        let page = log.page(0, usize::MAX, false);
        assert_eq!(page.chunks.len(), 2, "{page:?}");
        assert_eq!(page.chunks[0].bytes.len(), CHUNK);
        assert_eq!(page.chunks[1].bytes.len(), CHUNK);
    }

    #[test]
    fn a_run_stops_at_the_cap_when_the_cap_is_below_one_read() {
        // The bound is the smaller of one read and the cap. Were it one read whatever the cap, a run
        // under a smaller cap would be a chunk `trim` cannot drop, so the log would keep a read's worth
        // of output under a cap that said otherwise.
        let cap = CHUNK / 2;
        let read = vec![b'x'; cap / 4];
        let mut log = Log::new(cap as u64);
        for _ in 0..8 {
            log.push(SessionStream::Stdout, &read);
        }
        let page = log.page(0, usize::MAX, false);
        assert_eq!(page.chunks.len(), 1, "{page:?}");
        assert_eq!(
            page.chunks[0].bytes.len(),
            cap,
            "the run filled the cap and did not pass it: {page:?}"
        );
    }

    #[test]
    fn a_zero_cap_keeps_only_the_newest_chunk() {
        // `Some(0)` asks for no history, but a page still has to carry what arrived: the newest chunk
        // is the one chunk the log keeps, and everything older is reported dropped.
        let mut log = filled(0, CHUNK, 3);
        let page = log.page(0, usize::MAX, false);
        assert_eq!(page.chunks.len(), 1, "{page:?}");
        assert_eq!(page.chunks[0].seq, 2);
        assert_eq!(page.dropped_before, Some(2), "{page:?}");
    }

    #[test]
    fn a_cap_of_two_chunks_keeps_the_newest_two() {
        // The cap is a room, not a promise to keep the first thing that filled it: what a caller reading
        // a long-running command wants is the recent output, not the beginning.
        let mut log = filled(2 * CHUNK as u64, CHUNK, 5);
        let page = log.page(0, usize::MAX, false);
        assert_eq!(page.dropped_before, Some(3), "{page:?}");
        let kept: Vec<u64> = page.chunks.iter().map(|chunk| chunk.seq).collect();
        assert_eq!(kept, vec![3, 4], "the three oldest are gone: {page:?}");
    }

    #[test]
    fn a_cap_that_is_a_whole_number_of_chunks_holds_exactly_that_many() {
        // The boundary the arithmetic has to get right at both ends: a cap of exactly two chunks keeps
        // two, and the third arrival is what pushes the first out.
        let mut log = Log::new(2 * CHUNK as u64);
        log.push(SessionStream::Stdout, &[b'x'; CHUNK]);
        log.push(SessionStream::Stdout, &[b'x'; CHUNK]);
        assert_eq!(
            log.page(0, usize::MAX, false).dropped_before,
            None,
            "both fit"
        );

        log.push(SessionStream::Stdout, &[b'x'; CHUNK]);
        let page = log.page(0, usize::MAX, false);
        assert_eq!(page.dropped_before, Some(1), "{page:?}");
        assert_eq!(
            page.chunks.len(),
            2,
            "a cap of two chunks keeps two: {page:?}"
        );
    }

    #[test]
    fn a_chunk_larger_than_the_cap_is_the_one_thing_a_page_still_carries() {
        // A confine may declare a cap smaller than one read. The chunk that arrived is a fact, so it is
        // kept — and everything before it is not, which makes the overshoot one chunk rather than a
        // bound that was never applied.
        let mut log = filled(1024, CHUNK, 5);
        let page = log.page(0, usize::MAX, false);
        assert_eq!(page.dropped_before, Some(4), "{page:?}");
        assert_eq!(page.chunks.len(), 1, "{page:?}");
        assert_eq!(page.chunks[0].bytes.len(), CHUNK);
    }

    #[test]
    fn a_reader_that_keeps_up_is_never_told_about_a_gap() {
        // `dropped_before` answers "is my cursor behind", not "did this log ever drop anything", because
        // a reader told about a gap it does not have would go looking for output that never left.
        let mut log = filled(2 * CHUNK as u64, CHUNK, 2);
        let page = log.page(0, usize::MAX, false);
        assert_eq!(page.dropped_before, None, "{page:?}");

        log.push(SessionStream::Stdout, &[b'y'; CHUNK]);
        let current = log.page(2, usize::MAX, false);
        assert_eq!(current.dropped_before, None, "{current:?}");

        let behind = log.page(0, usize::MAX, false);
        assert_eq!(behind.dropped_before, Some(1), "{behind:?}");
    }

    #[test]
    fn a_reader_that_keeps_up_is_unaffected_by_one_that_falls_behind() {
        // Two cursors on one log, which is what two handles on one session are. Dropping the front for
        // the reader that fell behind must not take anything from the reader that did not.
        let mut log = filled(3 * CHUNK as u64, CHUNK, 3);
        let current = log.page(0, usize::MAX, false);
        assert_eq!(current.chunks.len(), 3);

        for _ in 0..3 {
            log.push(SessionStream::Stdout, &[b'y'; CHUNK]);
        }

        let behind = log.page(0, usize::MAX, false);
        assert_eq!(behind.dropped_before, Some(3), "{behind:?}");
        let current = log.page(3, usize::MAX, false);
        assert_eq!(current.dropped_before, None, "{current:?}");
        let seqs: Vec<u64> = current.chunks.iter().map(|chunk| chunk.seq).collect();
        assert_eq!(seqs, vec![3, 4, 5], "{current:?}");
    }

    #[test]
    fn a_cursor_past_the_end_reads_nothing_and_reports_no_gap() {
        let mut log = filled(1 << 20, CHUNK, 2);
        let page = log.page(9, usize::MAX, false);
        assert!(page.chunks.is_empty(), "{page:?}");
        assert_eq!(page.next_seq, 9);
        assert_eq!(page.dropped_before, None);
        assert!(
            !page.eof,
            "both streams are still open, so this is not the end"
        );
    }

    /// The contract every page an abandoned log answers must satisfy.
    fn assert_tail_contract(page: &SessionOutput) {
        if let Some(tail) = page.tail_lost {
            assert!(
                tail >= page.next_seq,
                "a tail must be at or after the page's next cursor: {page:?}"
            );
            assert!(
                page.chunks.iter().all(|chunk| chunk.seq < tail),
                "a page carrying a tail must carry no chunk at or after it: {page:?}"
            );
            assert!(page.eof, "a tail ends the output: {page:?}");
        }
    }

    #[test]
    fn an_abandoned_log_hands_over_held_chunks_before_naming_the_tail() {
        // The failure this guards: `tail_lost` used to be the page's cursor even when the page still
        // carried chunks, so a caller that reads it as "no more output" could drop them.
        let mut log = Log::new(1 << 20);
        log.push(SessionStream::Stdout, b"aaa");
        log.push(SessionStream::Stderr, b"bbb");
        log.push(SessionStream::Stdout, b"ccc");

        let behind = log.page(0, usize::MAX, true);
        assert_eq!(behind.chunks.len(), 3, "{behind:?}");
        assert_eq!(behind.next_seq, 3, "{behind:?}");
        assert_eq!(
            behind.tail_lost,
            Some(3),
            "the tail starts after the last chunk, not at the asked cursor: {behind:?}"
        );
        assert!(behind.eof, "{behind:?}");
        assert_tail_contract(&behind);

        // A reader that had already passed one chunk still gets the rest, and the tail still names
        // the end after them.
        let mid = log.page(2, usize::MAX, true);
        assert_eq!(
            mid.chunks.iter().map(|chunk| chunk.seq).collect::<Vec<_>>(),
            vec![2],
            "{mid:?}"
        );
        assert_eq!(mid.next_seq, 3, "{mid:?}");
        assert_eq!(mid.tail_lost, Some(3), "{mid:?}");
        assert!(mid.eof, "{mid:?}");
        assert_tail_contract(&mid);
    }

    #[test]
    fn a_cursor_behind_a_dropped_prefix_still_gets_the_held_chunks_before_the_tail() {
        // The prefix is gone, so the page names it through `dropped_before`; the held chunks and the
        // tail's position must still be consistent after the log was abandoned.
        let mut log = Log::new(8);
        log.push(SessionStream::Stdout, b"aaaa");
        log.push(SessionStream::Stderr, b"bbbb");
        log.push(SessionStream::Stdout, b"cccc");

        let page = log.page(0, usize::MAX, true);
        assert_eq!(page.dropped_before, Some(1), "{page:?}");
        assert_eq!(page.next_seq, 3, "{page:?}");
        assert_eq!(
            page.chunks
                .iter()
                .map(|chunk| chunk.seq)
                .collect::<Vec<_>>(),
            vec![1, 2],
            "{page:?}"
        );
        assert_eq!(page.tail_lost, Some(3), "{page:?}");
        assert!(page.eof, "{page:?}");
        assert_tail_contract(&page);
    }

    #[test]
    fn a_small_page_on_an_abandoned_log_names_the_tail_only_once_drained() {
        let mut log = Log::new(1 << 20);
        log.push(SessionStream::Stdout, b"aaaa");
        log.push(SessionStream::Stderr, b"bbbb");
        log.push(SessionStream::Stdout, b"cccc");

        let first = log.page(0, 4, true);
        assert_eq!(first.next_seq, 1, "{first:?}");
        assert_eq!(first.chunks.len(), 1, "{first:?}");
        assert_eq!(
            first.tail_lost, None,
            "a page before the last must not name the tail: {first:?}"
        );
        assert!(!first.eof, "{first:?}");
        assert_tail_contract(&first);

        let second = log.page(1, 4, true);
        assert_eq!(second.next_seq, 2, "{second:?}");
        assert_eq!(second.chunks.len(), 1, "{second:?}");
        assert_eq!(second.tail_lost, None, "{second:?}");
        assert!(!second.eof, "{second:?}");
        assert_tail_contract(&second);

        let last = log.page(2, 4, true);
        assert_eq!(last.next_seq, 3, "{last:?}");
        assert_eq!(last.chunks.len(), 1, "{last:?}");
        assert_eq!(last.tail_lost, Some(3), "{last:?}");
        assert!(last.eof, "{last:?}");
        assert_tail_contract(&last);

        // Once a page has named the tail, every later page names the same tail and carries nothing.
        let after = log.page(3, 4, true);
        assert!(after.chunks.is_empty(), "{after:?}");
        assert_eq!(after.next_seq, 3, "{after:?}");
        assert_eq!(after.tail_lost, Some(3), "{after:?}");
        assert!(after.eof, "{after:?}");
        assert_tail_contract(&after);
    }

    #[test]
    fn a_truncated_log_hands_over_held_chunks_before_naming_its_tail() {
        // A cancelled pump keeps what it drained, but a pipe that never reached EOF must not read
        // as a clean end of output once every pump has finished.
        let mut log = Log::new(1 << 20);
        log.push(SessionStream::Stdout, b"kept");
        log.mark_truncated();
        log.end_stream();
        let partial = log.page(0, usize::MAX, false);
        assert_eq!(partial.chunks.len(), 1, "{partial:?}");
        assert!(
            !partial.eof,
            "one pump is still open, so the output has not ended: {partial:?}"
        );
        assert_eq!(partial.tail_lost, None, "{partial:?}");

        log.end_stream();
        let page = log.page(0, usize::MAX, false);
        assert_eq!(page.chunks.len(), 1, "{page:?}");
        assert_eq!(page.next_seq, 1, "{page:?}");
        assert_eq!(page.tail_lost, Some(1), "{page:?}");
        assert!(page.eof, "{page:?}");
        assert_tail_contract(&page);
    }
}
