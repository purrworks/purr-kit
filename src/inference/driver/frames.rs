//! What a frame source is, and the loop every driver's stream runs.
//!
//! A driver's stream used to hold a live `reqwest::Response`, because that is where frames come
//! from — and because it did, the branch that matters most could not be reached by a test: the idle
//! timeout fires only when a stream says nothing, and a real HTTP response was the only thing that
//! could say nothing.
//!
//! So the source is an input. `Source` hands out one frame per `next`, a driver supplies the
//! network's, and a test supplies a list. The assembler stays pure either way: it was always a
//! function of frames, and now the frame's origin is too.

use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::{Stream, StreamExt};
use sse_stream::{Error as SseStreamError, Sse, SseStream};
use tokio::time::timeout;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::driver::transport::transport;
use crate::inference::{GenerateResponse, StreamEvent};
use crate::tracing::event;

/// One SSE event, reduced to the payload the drivers read.
#[derive(Debug, Default)]
pub(crate) struct Event {
    /// The event's data payload, empty when the block carried only metadata.
    pub(crate) data: String,
}

/// A source of frames, one future per frame.
pub(crate) trait Source: Send {
    /// The next frame.
    fn next(&mut self) -> Pin<Box<dyn Future<Output = Result<Event>> + Send + '_>>;
}

impl Source for Box<dyn Source> {
    fn next(&mut self) -> Pin<Box<dyn Future<Output = Result<Event>> + Send + '_>> {
        (**self).next()
    }
}

/// A frame source driven by hand in a test.
#[cfg(test)]
pub(crate) struct List {
    frames: Vec<Event>,
}

#[cfg(test)]
impl List {
    /// A source that answers each frame and then ends.
    pub(crate) fn new(frames: Vec<Event>) -> Self {
        let mut frames = frames;
        frames.reverse();
        Self { frames }
    }
}

#[cfg(test)]
impl Source for List {
    fn next(&mut self) -> Pin<Box<dyn Future<Output = Result<Event>> + Send + '_>> {
        let frame = self.frames.pop();
        Box::pin(async move {
            frame.ok_or_else(|| Error::new(ErrorKind::Truncated, "the stream ended").at("stream"))
        })
    }
}

/// A source that never answers, for the timeout case.
#[cfg(test)]
pub(crate) struct Never;

#[cfg(test)]
impl Source for Never {
    fn next(&mut self) -> Pin<Box<dyn Future<Output = Result<Event>> + Send + '_>> {
        Box::pin(std::future::pending())
    }
}

/// A source that is done.
#[cfg(test)]
pub(crate) struct Ended;

#[cfg(test)]
impl Source for Ended {
    fn next(&mut self) -> Pin<Box<dyn Future<Output = Result<Event>> + Send + '_>> {
        Box::pin(async { Err(Error::new(ErrorKind::Truncated, "the stream ended").at("stream")) })
    }
}

/// The largest raw bytes of one SSE event before it is parsed.
const MAX_SSE_EVENT_BYTES: usize = 16 * 1024 * 1024;

/// The largest raw bytes of one streamed response in total.
const MAX_SSE_STREAM_BYTES: usize = 64 * 1024 * 1024;

/// A stream failure from the byte limit or the HTTP body under it.
#[derive(Debug)]
enum SseFailure {
    /// The body stream itself failed.
    Request(reqwest::Error),
    /// One event or the whole stream crossed its byte limit.
    Limit(&'static str, usize),
}

impl std::fmt::Display for SseFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Request(error) => error.fmt(formatter),
            Self::Limit(what, limit) => {
                write!(
                    formatter,
                    "the {what} byte limit of {limit} bytes was exceeded"
                )
            }
        }
    }
}

impl std::error::Error for SseFailure {}

/// Counts raw SSE bytes before the event parser can accumulate an unbounded frame.
struct StreamBudget {
    max_event: usize,
    max_total: usize,
    total: usize,
    event: usize,
    line_has_content: bool,
    after_cr: bool,
}

impl StreamBudget {
    fn new(max_event: usize, max_total: usize) -> Self {
        Self {
            max_event,
            max_total,
            total: 0,
            event: 0,
            line_has_content: false,
            after_cr: false,
        }
    }

    fn observe(&mut self, bytes: &[u8]) -> std::result::Result<(), SseFailure> {
        if bytes.len() > self.max_total.saturating_sub(self.total) {
            return Err(SseFailure::Limit("total stream", self.max_total));
        }
        self.total += bytes.len();
        for &byte in bytes {
            self.event = self.event.saturating_add(1);
            if self.after_cr {
                self.after_cr = false;
                if byte == b'\n' {
                    if self.event > self.max_event {
                        return Err(SseFailure::Limit("event", self.max_event));
                    }
                    continue;
                }
            }
            match byte {
                b'\r' => {
                    self.after_cr = true;
                    if self.line_has_content {
                        self.line_has_content = false;
                    } else {
                        self.event = 0;
                    }
                }
                b'\n' => {
                    if self.line_has_content {
                        self.line_has_content = false;
                    } else {
                        self.event = 0;
                    }
                }
                _ => self.line_has_content = true,
            }
            if self.event > self.max_event {
                return Err(SseFailure::Limit("event", self.max_event));
            }
        }
        Ok(())
    }
}

/// The network's frame source.
pub(crate) struct Network {
    stream: Pin<Box<dyn Stream<Item = std::result::Result<Sse, SseStreamError>> + Send>>,
}

impl Network {
    /// Wrap a response body.
    pub(crate) fn new(response: reqwest::Response) -> Self {
        Self::with_limits(response, MAX_SSE_EVENT_BYTES, MAX_SSE_STREAM_BYTES)
    }

    fn with_limits(response: reqwest::Response, max_event: usize, max_total: usize) -> Self {
        // The budget counts the raw bytes the network sent, before the parser removes a leading BOM:
        // a BOM is still charged to the stream and cannot make the response look smaller.
        let stream = SseStream::from_bytes_stream(response.bytes_stream().scan(
            StreamBudget::new(max_event, max_total),
            |budget, item| {
                let checked = match item {
                    Ok(chunk) => {
                        let bytes: &[u8] = chunk.as_ref();
                        match budget.observe(bytes) {
                            Ok(()) => Ok(chunk),
                            Err(error) => Err(error),
                        }
                    }
                    Err(error) => Err(SseFailure::Request(error)),
                };
                std::future::ready(Some(checked))
            },
        ));
        Self {
            stream: Box::pin(stream),
        }
    }
}

/// One parsed SSE block, reduced to what the drivers read.
///
/// A block that carried only metadata has no data, and becomes an empty keep-alive frame that the
/// response loop skips.
fn frame_from_sse(sse: Sse) -> Event {
    Event {
        data: sse.data.unwrap_or_default(),
    }
}

impl Source for Network {
    fn next(&mut self) -> Pin<Box<dyn Future<Output = Result<Event>> + Send + '_>> {
        Box::pin(async move {
            match self.stream.next().await {
                Some(Ok(sse)) => Ok(frame_from_sse(sse)),
                Some(Err(error)) => Err(stream_error(error)),
                None => Err(Error::new(ErrorKind::Truncated, "the stream ended").at("stream")),
            }
        })
    }
}

/// One SSE failure, classified the way the failure itself is.
///
/// The HTTP body's own failure is passed to `transport` and keeps the kind that function assigns
/// it, so a timed-out stream stays `Timeout` instead of becoming `Unusable`. The byte limits and the
/// parser's refusals — malformed or strictly rejected lines, duplicate metadata, invalid UTF-8 and
/// unparsable integers — are this crate's own refusal to read the stream and stay `Unusable`.
fn stream_error(error: SseStreamError) -> Error {
    match error {
        SseStreamError::Body(error) => match error.downcast::<SseFailure>() {
            Ok(failure) => match *failure {
                SseFailure::Limit(what, limit) => Error::new(
                    ErrorKind::Unusable,
                    format!("the event stream exceeded its {what} limit of {limit} bytes"),
                )
                .at("stream"),
                SseFailure::Request(error) => transport(error).at("stream"),
            },
            Err(other) => Error::new(
                ErrorKind::Unusable,
                format!("the event stream broke: {other}"),
            )
            .at("stream"),
        },
        error => Error::new(
            ErrorKind::Unusable,
            format!("the event stream broke: {error}"),
        )
        .at("stream"),
    }
}

/// One call's stream: the frame loop, and the assembler's answer at the end.
pub(crate) struct ResponseStream<Assembler, S> {
    assembler: Assembler,
    source: S,
    idle: Duration,
    ended: bool,
    /// Frames the assembler was given, and what they weighed.
    ///
    /// Counted rather than derived: the answer a caller collects says nothing about how many frames
    /// carried it, and a stream that took eighty frames where it used to take three is a vendor
    /// change that no returned value reports.
    frames: u64,
    bytes: u64,
    /// The first stream-level failure, so `result` reports what ended the stream rather than the
    /// truncation that followed it.
    failure: Option<Error>,
}

impl<Assembler, S: Source> ResponseStream<Assembler, S> {
    /// Build one.
    pub(crate) fn new(assembler: Assembler, source: S, idle: Duration) -> Self {
        Self {
            assembler,
            source,
            idle,
            ended: false,
            frames: 0,
            bytes: 0,
            failure: None,
        }
    }

    /// End the stream, recording what it carried.
    ///
    /// One method rather than a line at each of the three ends, so the count is reported once and
    /// cannot be forgotten by a branch added later.
    fn finish(&mut self) {
        self.ended = true;
        event!(
            debug,
            frames = self.frames,
            bytes = self.bytes,
            "driver.stream.ended"
        );
    }

    /// Keep the first stream-level failure, because it explains everything after it.
    fn fail(&mut self, error: Error) -> Error {
        if self.failure.is_none() {
            self.failure = Some(error.clone());
        }
        error
    }
}

#[async_trait]
impl<Assembler, S> crate::inference::Stream for ResponseStream<Assembler, S>
where
    Assembler: StreamAssembler,
    S: Source,
{
    async fn next(&mut self) -> Option<Result<StreamEvent>> {
        if self.ended {
            return None;
        }
        loop {
            if let Some(event) = self.assembler.drain() {
                return Some(event);
            }
            if self.assembler.settled() {
                self.finish();
                return None;
            }
            let frame = match timeout(self.idle, self.source.next()).await {
                Err(_) => {
                    self.finish();
                    return Some(Err(self.fail(
                        Error::new(
                            ErrorKind::Timeout,
                            format!("the stream said nothing for {:?}", self.idle),
                        )
                        .at("stream"),
                    )));
                }
                Ok(frame) => frame,
            };
            match frame {
                // An empty event is a keep-alive, not a fragment: the driver skips it and waits for
                // the next frame, because a stream that is quiet is not a stream that ended.
                Ok(event) if event.data.is_empty() => continue,
                Ok(event) if event.data == "[DONE]" => {
                    if let Err(error) = self.assembler.done() {
                        self.finish();
                        return Some(Err(self.fail(error)));
                    }
                    if let Some(event) = self.assembler.drain() {
                        return Some(event);
                    }
                    if self.assembler.settled() {
                        self.finish();
                        return None;
                    }
                    continue;
                }
                Ok(event) => {
                    self.frames = self.frames.saturating_add(1);
                    self.bytes = self
                        .bytes
                        .saturating_add(u64::try_from(event.data.len()).unwrap_or(u64::MAX));
                    match self.assembler.apply(&event.data) {
                        Ok(Some(event)) => return Some(Ok(event)),
                        Ok(None) => continue,
                        Err(error) => {
                            self.finish();
                            return Some(Err(self.fail(error)));
                        }
                    }
                }
                Err(error) => {
                    self.finish();
                    // The assembler knows whether it settled: a stream that ended cleanly is not a
                    // stream that failed, and only the assembler can tell the two apart.
                    return if self.assembler.settled() {
                        None
                    } else {
                        Some(Err(self.fail(error)))
                    };
                }
            }
        }
    }

    fn result(self: Box<Self>) -> Result<GenerateResponse> {
        let ResponseStream {
            assembler, failure, ..
        } = *self;
        match failure {
            // A stream-level failure ended the stream before the answer could be trusted, so it wins
            // over whatever the assembler would have produced.
            Some(error) => {
                drop(assembler);
                Err(error)
            }
            None => StreamAssembler::result(Box::new(assembler)),
        }
    }

    async fn close(self: Box<Self>) {}
}

/// The assembler's half: turn a frame into an event, and answer at the end.
pub(crate) trait StreamAssembler: Send {
    /// One frame, if it is worth showing.
    fn apply(&mut self, data: &str) -> Result<Option<StreamEvent>>;

    /// An event this assembler produced but has not handed over yet.
    ///
    /// One frame can carry several increments — a parallel tool-call turn names all of its calls in
    /// one frame — and an assembler that keeps the extras here lets the loop hand them over before it
    /// reads another frame. The default is `None`, which is what an assembler that emits at most one
    /// event per frame needs.
    fn drain(&mut self) -> Option<Result<StreamEvent>> {
        None
    }

    /// The wire's explicit end marker arrived.
    ///
    /// Most assemblers settle on a terminal frame before this; an audio stream may use `[DONE]` as
    /// its only end, so the default does nothing and an assembler that can settle there does.
    fn done(&mut self) -> Result<()> {
        Ok(())
    }

    /// Whether the answer is settled, so a stream that ends early is reported rather than lost.
    fn settled(&self) -> bool;

    /// The answer, once the stream is done.
    fn result(self: Box<Self>) -> Result<GenerateResponse>;
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use super::*;
    use crate::inference::{FinishReason, GenerateResponse, ModelRef, Outcome, Stream as _};

    /// The bytes of a leading UTF-8 BOM.
    const UTF8_BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];

    type SseItem = std::result::Result<Sse, SseStreamError>;

    async fn events_from_chunks(chunks: Vec<Vec<u8>>) -> Vec<SseItem> {
        let source =
            futures_util::stream::iter(chunks.into_iter().map(|chunk| {
                Ok::<std::io::Cursor<Vec<u8>>, SseFailure>(std::io::Cursor::new(chunk))
            }));
        SseStream::from_bytes_stream(source).collect().await
    }

    fn ok_data(results: &[SseItem]) -> Vec<Option<&str>> {
        results
            .iter()
            .map(|result| match result {
                Ok(sse) => sse.data.as_deref(),
                Err(error) => panic!("expected an event, got {error:?}"),
            })
            .collect()
    }

    struct Answer;

    impl StreamAssembler for Answer {
        fn apply(&mut self, data: &str) -> Result<Option<StreamEvent>> {
            Ok(Some(StreamEvent::Text {
                index: 0,
                text: data.to_owned(),
            }))
        }

        fn settled(&self) -> bool {
            false
        }

        fn result(self: Box<Self>) -> Result<GenerateResponse> {
            Ok(GenerateResponse {
                model: ModelRef::new("openai/gpt-5").unwrap(),
                message: crate::message::Message::assistant("done"),
                finish: FinishReason::Stop,
                outcome: Outcome::default(),
                warnings: Vec::new(),
            })
        }
    }

    #[tokio::test]
    async fn a_stream_that_never_answers_is_a_timeout() {
        // The one branch that a live response could not exercise: the idle window. A source that
        // never answers is the only way to reach it without a server, and the error is a timeout,
        // not a truncation.
        let mut stream = ResponseStream::new(Answer, Never, Duration::from_millis(50));
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Timeout);
        assert_eq!(error.field.as_deref(), Some("stream"));
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn a_stream_of_frames_becomes_events_and_an_answer() {
        let frames = vec![
            Event {
                data: "one".to_owned(),
            },
            Event::default(),
            Event {
                data: "two".to_owned(),
            },
        ];
        let mut stream = ResponseStream::new(Answer, List::new(frames), Duration::from_secs(1));
        assert!(matches!(
            stream.next().await,
            Some(Ok(StreamEvent::Text { text, .. })) if text == "one"
        ));
        // The keep-alive between them is not an event.
        assert!(matches!(
            stream.next().await,
            Some(Ok(StreamEvent::Text { text, .. })) if text == "two"
        ));
        assert_eq!(
            stream.next().await.unwrap().unwrap_err().kind,
            ErrorKind::Truncated
        );
    }

    /// A source that yields one terminal frame and then never answers again.
    struct TerminalThenNever {
        sent: bool,
    }

    impl Source for TerminalThenNever {
        fn next(&mut self) -> Pin<Box<dyn Future<Output = Result<Event>> + Send + '_>> {
            if self.sent {
                return Box::pin(std::future::pending());
            }
            self.sent = true;
            Box::pin(async {
                Ok(Event {
                    data: "terminal".to_owned(),
                })
            })
        }
    }

    /// An assembler that settles on its first frame.
    struct Settling {
        done: bool,
    }

    impl StreamAssembler for Settling {
        fn apply(&mut self, data: &str) -> Result<Option<StreamEvent>> {
            assert_eq!(data, "terminal");
            self.done = true;
            Ok(Some(StreamEvent::End {
                finish: FinishReason::Stop,
            }))
        }

        fn settled(&self) -> bool {
            self.done
        }

        fn result(self: Box<Self>) -> Result<GenerateResponse> {
            Ok(GenerateResponse {
                model: ModelRef::new("openai/gpt-5").unwrap(),
                message: crate::message::Message::assistant("done"),
                finish: FinishReason::Stop,
                outcome: Outcome::default(),
                warnings: Vec::new(),
            })
        }
    }

    #[tokio::test]
    async fn a_settled_stream_does_not_wait_for_another_frame() {
        let mut stream = ResponseStream::new(
            Settling { done: false },
            TerminalThenNever { sent: false },
            Duration::from_millis(50),
        );
        assert!(matches!(
            stream.next().await,
            Some(Ok(StreamEvent::End {
                finish: FinishReason::Stop
            }))
        ));
        let next = tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .unwrap();
        assert!(
            next.is_none(),
            "a settled stream ends before the source goes idle"
        );
    }

    #[tokio::test]
    async fn a_source_that_ends_is_truncated_by_the_assembler_not_the_loop() {
        let mut stream = ResponseStream::new(Answer, Ended, Duration::from_secs(1));
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Truncated);
    }

    /// A source that fails with an error of its own, so the loop can be shown preserving it.
    struct Broken;

    impl Source for Broken {
        fn next(&mut self) -> Pin<Box<dyn Future<Output = Result<Event>> + Send + '_>> {
            Box::pin(async {
                Err(Error::new(ErrorKind::Unavailable, "the connection dropped").at("stream"))
            })
        }
    }

    #[tokio::test]
    async fn a_stream_timeout_is_the_error_result_reports() {
        let mut stream = ResponseStream::new(Answer, Never, Duration::from_millis(50));
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Timeout);
        assert_eq!(Box::new(stream).result().unwrap_err(), error);
    }

    #[tokio::test]
    async fn a_source_failure_is_the_error_result_reports() {
        let mut stream = ResponseStream::new(Answer, Broken, Duration::from_secs(1));
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert_eq!(Box::new(stream).result().unwrap_err(), error);
    }

    #[tokio::test]
    async fn a_done_frame_that_settles_without_an_event_finishes_the_stream() {
        struct SettledOnDone {
            done: bool,
        }

        impl StreamAssembler for SettledOnDone {
            fn apply(&mut self, _data: &str) -> Result<Option<StreamEvent>> {
                Ok(None)
            }

            fn done(&mut self) -> Result<()> {
                self.done = true;
                Ok(())
            }

            fn settled(&self) -> bool {
                self.done
            }

            fn result(self: Box<Self>) -> Result<GenerateResponse> {
                Ok(GenerateResponse {
                    model: ModelRef::new("openai/gpt-5").unwrap(),
                    message: crate::message::Message::assistant("done"),
                    finish: FinishReason::Stop,
                    outcome: Outcome::default(),
                    warnings: Vec::new(),
                })
            }
        }

        let frames = vec![Event {
            data: "[DONE]".to_owned(),
        }];
        let mut stream = ResponseStream::new(
            SettledOnDone { done: false },
            List::new(frames),
            Duration::from_secs(1),
        );
        assert!(stream.next().await.is_none());
        assert!(
            stream.ended,
            "a done frame that settles without a queued event still finishes the stream"
        );
    }

    #[tokio::test]
    async fn a_stream_without_a_bom_reaches_its_events_unchanged() {
        let results = events_from_chunks(vec![b"data: plain\n\n".to_vec()]).await;
        assert_eq!(ok_data(&results), vec![Some("plain")]);
    }

    #[tokio::test]
    async fn plain_sse_emits_one_frame_per_event_with_joined_data_lines() {
        let results =
            events_from_chunks(vec![b"data: one\ndata: two\n\ndata: three\n\n".to_vec()]).await;
        assert_eq!(ok_data(&results), vec![Some("one\ntwo"), Some("three")]);
    }

    #[tokio::test]
    async fn a_comment_line_is_ignored() {
        let results = events_from_chunks(vec![b": keep-alive\ndata: ok\n\n".to_vec()]).await;
        assert_eq!(ok_data(&results), vec![Some("ok")]);
    }

    #[tokio::test]
    async fn a_bom_in_the_first_chunk_is_removed() {
        let mut chunk = UTF8_BOM.to_vec();
        chunk.extend_from_slice(b"data: bom\n\n");
        let results = events_from_chunks(vec![chunk]).await;
        assert_eq!(ok_data(&results), vec![Some("bom")]);
    }

    #[tokio::test]
    async fn a_bom_split_across_two_chunks_is_removed() {
        for split in 1..UTF8_BOM.len() {
            let first = UTF8_BOM[..split].to_vec();
            let mut second = UTF8_BOM[split..].to_vec();
            second.extend_from_slice(b"data: split\n\n");
            let results = events_from_chunks(vec![first, second]).await;
            assert_eq!(ok_data(&results), vec![Some("split")], "split {split}");
        }
    }

    #[tokio::test]
    async fn a_bom_split_across_three_chunks_survives_empty_chunks() {
        let mut last = vec![UTF8_BOM[2]];
        last.extend_from_slice(b"data: empty\n\n");
        let results = events_from_chunks(vec![
            Vec::new(),
            vec![UTF8_BOM[0]],
            Vec::new(),
            vec![UTF8_BOM[1]],
            Vec::new(),
            last,
            Vec::new(),
        ])
        .await;
        assert_eq!(ok_data(&results), vec![Some("empty")]);
    }

    #[tokio::test]
    async fn a_bom_after_the_first_line_is_not_removed() {
        let mut second = UTF8_BOM.to_vec();
        second.extend_from_slice(b"data: second\n\n");
        let results = events_from_chunks(vec![b"data: first\n\n".to_vec(), second]).await;
        assert_eq!(results.len(), 2, "{results:?}");
        assert!(
            matches!(&results[0], Ok(sse) if sse.data.as_deref() == Some("first")),
            "{results:?}"
        );
        assert!(
            matches!(&results[1], Err(SseStreamError::InvalidLine)),
            "{results:?}"
        );

        let mut line = b"data: first\n".to_vec();
        line.extend_from_slice(&UTF8_BOM);
        line.extend_from_slice(b"data: second\n\n");
        let results = events_from_chunks(vec![line]).await;
        assert!(
            matches!(results.as_slice(), [Err(SseStreamError::InvalidLine)]),
            "{results:?}"
        );
    }

    #[tokio::test]
    async fn a_partial_bom_that_turns_into_other_bytes_is_not_dropped() {
        // EF BB 80 spells U+FEC0, so keeping it turns the first line into an unknown field; if
        // the staged bytes were dropped the line would become `data:` and yield an event.
        let mut body = vec![0x80];
        body.extend_from_slice(b"data: dropped\n\n");
        let results = events_from_chunks(vec![vec![0xEF], vec![0xBB], body]).await;
        assert!(
            matches!(results.as_slice(), [Err(SseStreamError::InvalidLine)]),
            "{results:?}"
        );
    }

    #[tokio::test]
    async fn a_lone_ef_followed_by_other_bytes_is_not_dropped() {
        let results = events_from_chunks(vec![vec![0xEF], b"data: dropped\n\n".to_vec()]).await;
        assert!(
            matches!(results.as_slice(), [Err(SseStreamError::InvalidLine)]),
            "{results:?}"
        );
    }

    #[tokio::test]
    async fn a_stream_ending_in_an_incomplete_bom_yields_no_event() {
        for ending in [vec![0xEF], vec![0xEF, 0xBB]] {
            let results = events_from_chunks(vec![ending]).await;
            assert!(results.is_empty(), "{results:?}");
        }
    }

    #[tokio::test]
    async fn an_incomplete_tail_at_eof_is_dropped_without_an_error() {
        // `sse-stream` 0.2.6 dispatches a line only when its terminator arrives and never flushes
        // the unfinished tail, so a truncated final line or unterminated event is discarded.
        for ending in [
            b"data: no newline".to_vec(),
            b"data: no blank line\n".to_vec(),
            b"data: \xE4\xB8".to_vec(),
        ] {
            let results = events_from_chunks(vec![ending]).await;
            assert!(results.is_empty(), "{results:?}");
        }

        let results = events_from_chunks(vec![b"data: kept\n\ndata: tail".to_vec()]).await;
        assert_eq!(ok_data(&results), vec![Some("kept")]);
    }

    #[tokio::test]
    async fn crlf_and_bare_cr_terminate_lines_and_events() {
        let results = events_from_chunks(vec![b"data: a\r\ndata: b\r\n\r\n".to_vec()]).await;
        assert_eq!(ok_data(&results), vec![Some("a\nb")]);

        let results = events_from_chunks(vec![b"data: a\rdata: b\r\r".to_vec()]).await;
        assert_eq!(ok_data(&results), vec![Some("a\nb")]);
    }

    #[tokio::test]
    async fn a_crlf_split_across_chunks_is_one_line_break() {
        let results = events_from_chunks(vec![
            b"data: a\r".to_vec(),
            b"\ndata: b\r".to_vec(),
            b"\n\r".to_vec(),
            b"\n".to_vec(),
        ])
        .await;
        assert_eq!(ok_data(&results), vec![Some("a\nb")]);
    }

    #[tokio::test]
    async fn invalid_utf8_in_a_complete_line_is_a_parse_error() {
        let results = events_from_chunks(vec![b"data: \xFF\n\n".to_vec()]).await;
        assert!(
            matches!(results.as_slice(), [Err(SseStreamError::Utf8Parse(_))]),
            "{results:?}"
        );
    }

    #[tokio::test]
    async fn a_utf8_character_split_across_chunks_is_not_corrupted() {
        let results =
            events_from_chunks(vec![b"data: \xE4\xB8".to_vec(), b"\xAD\n\n".to_vec()]).await;
        assert_eq!(ok_data(&results), vec![Some("中")]);
    }

    #[tokio::test]
    async fn an_unknown_field_or_line_without_a_colon_is_invalid() {
        for body in [
            b"foo: bar\n\n".to_vec(),
            b"data\n\n".to_vec(),
            b"data: ok\nno-colon\n\n".to_vec(),
            b"\xEFx\n\n".to_vec(),
        ] {
            let results = events_from_chunks(vec![body]).await;
            assert!(
                matches!(results.as_slice(), [Err(SseStreamError::InvalidLine)]),
                "{results:?}"
            );
        }
    }

    #[tokio::test]
    async fn duplicate_metadata_lines_are_rejected() {
        let results = events_from_chunks(vec![b"event: a\nevent: b\n\n".to_vec()]).await;
        assert!(
            matches!(
                results.as_slice(),
                [Err(SseStreamError::DuplicatedEventLine)]
            ),
            "{results:?}"
        );

        let results = events_from_chunks(vec![b"id: 1\nid: 2\n\n".to_vec()]).await;
        assert!(
            matches!(results.as_slice(), [Err(SseStreamError::DuplicatedIdLine)]),
            "{results:?}"
        );

        let results = events_from_chunks(vec![b"retry: 1\nretry: 2\n\n".to_vec()]).await;
        assert!(
            matches!(results.as_slice(), [Err(SseStreamError::DuplicatedRetry)]),
            "{results:?}"
        );
    }

    #[tokio::test]
    async fn an_invalid_retry_value_is_a_parse_error() {
        let results = events_from_chunks(vec![b"retry: soon\n\n".to_vec()]).await;
        assert!(
            matches!(results.as_slice(), [Err(SseStreamError::IntParse(_))]),
            "{results:?}"
        );
    }

    #[tokio::test]
    async fn metadata_only_blocks_become_empty_keep_alive_frames_and_are_skipped() {
        let results = events_from_chunks(vec![
            b"event: ping\n\nretry: 42\n\nid: 7\n\ndata: real\n\n".to_vec(),
        ])
        .await;
        assert_eq!(results.len(), 4, "{results:?}");
        assert!(
            matches!(&results[0], Ok(sse) if sse.event.as_deref() == Some("ping") && sse.data.is_none()),
            "{results:?}"
        );
        assert!(
            matches!(&results[1], Ok(sse) if sse.retry == Some(42) && sse.data.is_none()),
            "{results:?}"
        );
        assert!(
            matches!(&results[2], Ok(sse) if sse.id.as_deref() == Some("7") && sse.data.is_none()),
            "{results:?}"
        );
        assert_eq!(results[3].as_ref().unwrap().data.as_deref(), Some("real"));

        let frames: Vec<Event> = results
            .into_iter()
            .map(|result| frame_from_sse(result.unwrap()))
            .collect();
        assert_eq!(
            frames.iter().filter(|frame| frame.data.is_empty()).count(),
            3
        );
        let mut stream = ResponseStream::new(Answer, List::new(frames), Duration::from_secs(1));
        assert!(matches!(
            stream.next().await,
            Some(Ok(StreamEvent::Text { text, .. })) if text == "real"
        ));
    }

    #[test]
    fn a_non_transport_sse_failure_stays_unusable() {
        let invalid = vec![0xff_u8];
        let utf8 = SseStreamError::Utf8Parse(std::str::from_utf8(&invalid).unwrap_err());
        let int = SseStreamError::IntParse("not a number".parse::<u64>().unwrap_err());
        let foreign: Box<dyn std::error::Error + Send + Sync> =
            Box::new(std::io::Error::other("body failed"));
        for error in [
            utf8,
            SseStreamError::InvalidLine,
            SseStreamError::DuplicatedEventLine,
            SseStreamError::DuplicatedIdLine,
            SseStreamError::DuplicatedRetry,
            int,
            SseStreamError::Body(foreign),
        ] {
            let error = stream_error(error);
            assert_eq!(error.kind, ErrorKind::Unusable);
            assert_eq!(error.field.as_deref(), Some("stream"));
        }

        let error = stream_error(SseStreamError::Body(Box::new(SseFailure::Limit(
            "event", 64,
        ))));
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(error.field.as_deref(), Some("stream"));
        assert!(
            error.message.contains("event") && error.message.contains("64"),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn an_sse_transport_timeout_is_a_timeout_not_unusable() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let _ = stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 100\r\nConnection: close\r\n\r\n",
                )
                .await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        });
        let response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{address}/"))
            .timeout(Duration::from_millis(100))
            .send()
            .await
            .unwrap();

        let mut network = Network::new(response);
        let error = network.next().await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Timeout, "{error}");
        assert_eq!(error.field.as_deref(), Some("stream"));
        server.abort();
    }

    #[tokio::test]
    async fn a_body_transport_failure_keeps_the_transport_classification() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let _ = stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 100\r\nConnection: close\r\n\r\ndata: a\n\n",
                )
                .await;
        });
        let response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();

        let mut network = Network::new(response);
        let event = network.next().await.unwrap();
        assert_eq!(event.data, "a");
        let error = network.next().await.unwrap_err();
        // The downcast reaches `transport`, which classifies reqwest's body decode failure as
        // `Unusable` with reqwest's own message rather than the generic "event stream broke" text.
        assert_eq!(error.kind, ErrorKind::Unusable, "{error}");
        assert!(error.message.contains("decoding response body"), "{error}");
        assert!(!error.message.contains("the event stream broke"), "{error}");
        assert_eq!(error.field.as_deref(), Some("stream"));
        server.abort();
    }

    #[test]
    fn the_sse_budget_resets_at_an_event_boundary_and_bounds_both_sizes() {
        let mut budget = StreamBudget::new(32, 128);
        budget.observe(b"data: ok\n\n").unwrap();
        budget.observe(b"data: still ok\n\n").unwrap();
        match budget
            .observe(b"data: 0123456789012345678901234567890123456789\n")
            .unwrap_err()
        {
            SseFailure::Limit("event", 32) => {}
            other => panic!("expected the event limit, got {other:?}"),
        }

        let mut total = StreamBudget::new(32, 16);
        total.observe(b"data: a\n\n").unwrap();
        match total.observe(b"data: b\n\n").unwrap_err() {
            SseFailure::Limit("total stream", 16) => {}
            other => panic!("expected the stream limit, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_network_response_starting_with_a_bom_yields_its_event() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let mut answer =
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                    .to_vec();
            answer.extend_from_slice(&UTF8_BOM);
            answer.extend_from_slice(b"data: bom\n\n");
            let _ = stream.write_all(&answer).await;
        });
        let response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();

        let mut network = Network::new(response);
        let event = network.next().await.unwrap();
        assert_eq!(event.data, "bom");
        server.abort();
    }

    #[tokio::test]
    async fn a_transport_timeout_after_a_bom_prefix_stays_a_timeout() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let _ = stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 100\r\nConnection: close\r\n\r\n",
                )
                .await;
            let _ = stream.write_all(&[0xEF]).await;
            let _ = stream.flush().await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        });
        let response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{address}/"))
            .timeout(Duration::from_millis(100))
            .send()
            .await
            .unwrap();

        let mut network = Network::new(response);
        let error = network.next().await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Timeout, "{error}");
        assert_eq!(error.field.as_deref(), Some("stream"));
        server.abort();
    }

    #[tokio::test]
    async fn a_leading_bom_still_counts_toward_the_raw_stream_budget() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            // Three BOM bytes plus nine body bytes: a budget after the parser would see nine, not twelve.
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n\xEF\xBB\xBFdata: x\n\n")
                .await;
        });
        let response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();

        let mut network = Network::with_limits(response, 64, 10);
        let error = network.next().await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{error}");
        assert!(
            error.message.contains("total stream") && error.message.contains("10"),
            "{error:?}"
        );
        server.abort();
    }

    #[tokio::test]
    async fn an_oversized_sse_event_is_refused_before_it_is_parsed() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let mut answer = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: ".to_vec();
            answer.extend_from_slice(&[b'x'; 256]);
            let _ = stream.write_all(&answer).await;
        });
        let response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();

        let mut network = Network::with_limits(response, 64, 1024);
        let error = network.next().await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{error}");
        assert_eq!(error.field.as_deref(), Some("stream"));
        assert!(
            error.message.contains("event") && error.message.contains("64"),
            "{error:?}"
        );
        server.abort();
    }

    #[tokio::test]
    async fn an_oversized_sse_stream_is_refused_by_its_total_limit() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let _ = stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: xxxxxxxxxx\n\n",
                )
                .await;
        });
        let response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();

        let mut network = Network::with_limits(response, 64, 16);
        let error = network.next().await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{error}");
        assert!(
            error.message.contains("total stream") && error.message.contains("16"),
            "{error:?}"
        );
        server.abort();
    }

    #[tokio::test]
    async fn an_assembler_failure_is_the_error_result_reports() {
        struct Refusing;

        impl StreamAssembler for Refusing {
            fn apply(&mut self, _data: &str) -> Result<Option<StreamEvent>> {
                Err(Error::new(ErrorKind::Unusable, "a malformed frame").at("event"))
            }

            fn settled(&self) -> bool {
                false
            }

            fn result(self: Box<Self>) -> Result<GenerateResponse> {
                Err(Error::new(ErrorKind::Truncated, "assembled too late").at("stream"))
            }
        }

        let frames = vec![Event {
            data: "one".to_owned(),
        }];
        let mut stream = ResponseStream::new(Refusing, List::new(frames), Duration::from_secs(1));
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(Box::new(stream).result().unwrap_err(), error);
    }
}
