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
use eventsource_stream::{Event, Eventsource};
use futures_util::StreamExt;
use tokio::time::timeout;

use crate::error::{Error, ErrorKind, Result};
use crate::inference::{GenerateResponse, StreamEvent};
use crate::tracing::event;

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

/// The network's frame source.
pub(crate) struct Network {
    stream: Pin<
        Box<
            dyn futures_util::Stream<
                    Item = std::result::Result<
                        Event,
                        eventsource_stream::EventStreamError<reqwest::Error>,
                    >,
                > + Send,
        >,
    >,
}

impl Network {
    /// Wrap a response body.
    pub(crate) fn new(response: reqwest::Response) -> Self {
        Self {
            stream: Box::pin(response.bytes_stream().eventsource()),
        }
    }
}

impl Source for Network {
    fn next(&mut self) -> Pin<Box<dyn Future<Output = Result<Event>> + Send + '_>> {
        Box::pin(async move {
            match self.stream.next().await {
                Some(Ok(event)) => Ok(event),
                Some(Err(error)) => Err(Error::new(
                    ErrorKind::Unusable,
                    format!("the event stream broke: {error}"),
                )
                .at("stream")),
                None => Err(Error::new(ErrorKind::Truncated, "the stream ended").at("stream")),
            }
        })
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
                ..Event::default()
            },
            Event::default(),
            Event {
                data: "two".to_owned(),
                ..Event::default()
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
                    ..Event::default()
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
            ..Event::default()
        }];
        let mut stream = ResponseStream::new(Refusing, List::new(frames), Duration::from_secs(1));
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable);
        assert_eq!(Box::new(stream).result().unwrap_err(), error);
    }
}
