//! The HTTP rules every vendor driver shares.
//!
//! The client, its per-call deadline, request and response headers, a `Retry-After` and transport
//! failures belong above any one vendor: a gateway speaks the same transport even when its error
//! codes have a vendor's vocabulary. A header that cannot cross the wire and a delay a host asked for
//! are facts about HTTP, not about a host — so they are decided once here rather than once per driver,
//! where the weaker of two copies would quietly become the rule.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

use crate::error::{Error, ErrorKind, Result};
#[cfg(any(feature = "openai", feature = "dashscope", feature = "minimax"))]
use crate::tracing::{Marked, Span, event, span};

/// The span one request runs under: which provider, which resource, and whether the answer streams.
///
/// A span rather than an event because the fact is an interval: no return value carries how long a
/// call took, and a subscriber pairing a start with an end is the only thing that can report it.
#[cfg(any(feature = "openai", feature = "dashscope", feature = "minimax"))]
pub(crate) fn request_span(provider: &str, method: &str, streaming: bool) -> Span {
    span!(
        "driver.request",
        provider = provider,
        method = method,
        stream = streaming
    )
}

/// What crossed the wire, recorded where the driver already read it.
///
/// The status, the byte count and the interval are the three facts the decoded answer does not carry:
/// a caller holding a `GenerateResponse` cannot say what the host answered with or how long it took.
/// `request_id` is returned, and is repeated here because an event that cannot be joined to the
/// host's own log is a line nobody can act on.
///
/// `bytes` is `None` for a streamed call: the body has not arrived yet, and the byte count of a stream
/// is what `driver.stream.ended` reports when it ends rather than a zero claimed here.
#[cfg(any(feature = "openai", feature = "dashscope", feature = "minimax"))]
pub(crate) fn answered(
    request: &Span,
    status: u16,
    bytes: Option<usize>,
    request_id: Option<&str>,
    marked: Marked,
) {
    event!(
        debug,
        parent: request,
        status = crate::tracing::debug(status),
        bytes = crate::tracing::debug(bytes),
        millis = marked.millis(),
        request_id = crate::tracing::debug(request_id),
        "driver.response"
    );
}

/// Join an endpoint's base URL to one of its vendor-known resource paths.
///
/// Trailing slashes on the base are removed so exactly one slash separates it from the resource. A
/// gateway's `api-version` is appended as a query parameter, never as another path segment.
pub(crate) fn endpoint_url(
    base_url: &str,
    resource_path: &str,
    api_version: Option<&str>,
) -> String {
    let mut url = format!("{}/{}", base_url.trim_end_matches('/'), resource_path);
    if let Some(version) = api_version {
        url.push_str("?api-version=");
        url.push_str(version);
    }
    url
}

/// The largest successful non-streaming response body a driver buffers before decoding.
const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;

/// The largest error response body kept for a vendor's own refusal prose.
const MAX_ERROR_RESPONSE_BYTES: usize = 1024 * 1024;

/// One driver's HTTP client, with the deadlines a call carries.
///
/// The underlying client has no total deadline: `reqwest`'s client-level timeout includes reading
/// the body, so it would cut a stream while its frames were still arriving. A whole call carries
/// `timeout` on its request instead; a stream's send is bounded by `timeout` through
/// [`Client::send`] for connect and response headers only, and its body is bounded by the driver's
/// idle window.
///
/// Redirects are refused rather than followed: a gateway answering 3xx must not carry a
/// credentialed request to a host the caller never named.
#[derive(Debug, Clone)]
pub(crate) struct Client {
    agent: reqwest::Client,
    timeout: Duration,
}

/// Give `reqwest` the provider this crate links.
///
/// `reqwest` 0.13 has no ring feature: `rustls` there expands to aws-lc-rs, a C and cmake build that
/// every consumer would then need a toolchain for. So this crate enables `rustls-no-provider`, which
/// leaves the provider to whoever links one, links ring itself, and installs it here — because
/// `reqwest` reads the **installed** default rather than deriving one from crate features, and a
/// provider that is linked but not installed is a panic on the first handshake.
///
/// `install_default` answers `Err` when a provider is already installed, and the answer is ignored: a
/// binary that chose aws-lc, or pinned a provider of its own, keeps it and this call changes nothing.
fn install_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

impl Client {
    /// Build a client for a driver's configured whole-call deadline.
    pub(crate) fn new(timeout: Duration) -> Result<Self> {
        install_provider();
        let agent = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|error| {
                Error::invalid(format!("the HTTP client could not be built: {error}"))
                    .at("endpoint")
            })?;
        Ok(Self { agent, timeout })
    }

    /// One request: a whole call carries the deadline through the body, while a stream leaves its
    /// body to the idle window and only its headers are bounded in [`Client::send`].
    pub(crate) fn post(&self, url: String, streaming: bool) -> reqwest::RequestBuilder {
        let builder = self.agent.post(url);
        if streaming {
            builder
        } else {
            builder.timeout(self.timeout)
        }
    }

    /// Send one request, bounding a stream's wait for connect and response headers.
    ///
    /// # Errors
    ///
    /// The configured deadline elapsed before response headers arrived, or the transport failed.
    pub(crate) async fn send(
        &self,
        builder: reqwest::RequestBuilder,
        streaming: bool,
    ) -> Result<reqwest::Response> {
        if streaming {
            match tokio::time::timeout(self.timeout, builder.send()).await {
                Ok(result) => result.map_err(transport),
                Err(_) => Err(Error::new(
                    ErrorKind::Timeout,
                    format!("no response headers arrived within {:?}", self.timeout),
                )),
            }
        } else {
            builder.send().await.map_err(transport)
        }
    }
}

/// Read a whole non-streaming response body, refusing one above its response class limit.
///
/// A declared `Content-Length` is refused before the body is read, and the streaming read keeps a
/// running total because a server may omit the header or understate it.
pub(crate) async fn body_bytes(response: reqwest::Response) -> Result<Vec<u8>> {
    let limit = if response.status().is_success() {
        MAX_RESPONSE_BYTES
    } else {
        MAX_ERROR_RESPONSE_BYTES
    };
    read_limited(response, limit).await
}

/// Read a whole non-streaming response as lossy UTF-8, bounded by [`body_bytes`].
pub(crate) async fn body_text(response: reqwest::Response) -> Result<String> {
    let bytes = body_bytes(response).await?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Read one response body within the call's deadline.
///
/// A streamed request deliberately carries no total `reqwest` deadline, because its body belongs to
/// the driver's idle window. A non-success answer's body is not a stream, so reading it is bounded
/// by the configured deadline instead of waiting for as long as the peer holds the socket open.
pub(crate) async fn body_text_within(
    response: reqwest::Response,
    timeout: Duration,
) -> Result<String> {
    match tokio::time::timeout(timeout, body_text(response)).await {
        Ok(result) => result,
        Err(_) => Err(Error::new(
            ErrorKind::Timeout,
            format!("no response body arrived within {timeout:?}"),
        )
        .at("body")),
    }
}

/// Read one response body into memory, never accumulating past `limit` bytes.
async fn read_limited(mut response: reqwest::Response, limit: usize) -> Result<Vec<u8>> {
    if let Some(length) = response.content_length()
        && length > limit as u64
    {
        return Err(Error::new(
            ErrorKind::Unusable,
            format!("the response body is {length} bytes, above the {limit}-byte limit"),
        )
        .at("body"));
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(transport)? {
        if body.len().saturating_add(chunk.len()) > limit {
            return Err(Error::new(
                ErrorKind::Unusable,
                format!("the response body exceeded the {limit}-byte limit"),
            )
            .at("body"));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// One response header, when it is there and readable.
pub(crate) fn header(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

/// The provider's request id, under either name the hosts use.
///
/// The vendor names it `request-id`, while a gateway speaking the same wire commonly sends
/// `x-request-id`. They are two different headers, not two spellings, so both are read: without the
/// fallback a log from a gateway deployment could not be joined to the host's log.
pub(crate) fn request_id(headers: &HeaderMap) -> Option<String> {
    header(headers, "request-id").or_else(|| header(headers, "x-request-id"))
}

/// One header, or the error naming which one could not be built.
///
/// A header that does not fit is refused where the request is assembled rather than dropped: a
/// request that reached a gateway without it would fail as the wrong kind of call, not as the typing
/// mistake it is.
pub(crate) fn insert(headers: &mut HeaderMap, name: &str, value: &str) -> Result<()> {
    let name = HeaderName::try_from(name)
        .map_err(|_| Error::invalid(format!("{name:?} is not a header name")).at("headers"))?;
    let value = HeaderValue::try_from(value).map_err(|_| {
        Error::invalid(format!("the value for {name} cannot be sent")).at("headers")
    })?;
    headers.insert(name, value);
    Ok(())
}

/// How long a `Retry-After` asks for, in milliseconds, against a clock the caller supplies.
///
/// Two forms are legal on the wire and both appear in practice: a number of seconds, and an HTTP
/// date. The clock is a parameter rather than a read so that the function is a fact about the header
/// and not about when the test ran. A value whose delay cannot be held in `u64` milliseconds reports
/// no delay rather than a saturated one.
pub(crate) fn retry_after_millis(value: &str, now_epoch_millis: u64) -> Option<u64> {
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    if let Ok(seconds) = value.parse::<u64>() {
        return seconds.checked_mul(1_000);
    }
    let at = http_date_epoch_millis(value)?;
    Some(at.saturating_sub(now_epoch_millis))
}

/// Milliseconds since the epoch, for turning a date-shaped `Retry-After` into a delay.
pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| u64::try_from(since.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or_default()
}

/// An IMF-fixdate, as Unix milliseconds.
///
/// `Sun, 06 Nov 1994 08:49:37 GMT`. The two obsolete forms RFC 7231 still permits are not parsed: a
/// header that arrives in one of them is a header this crate does not understand, and inventing a
/// delay is worse than reporting none.
fn http_date_epoch_millis(value: &str) -> Option<u64> {
    let mut parts = value.split_whitespace();
    let _weekday = parts.next()?;
    let day = parts.next()?.parse::<i64>().ok()?;
    let month = match parts.next()? {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year = parts.next()?.parse::<i64>().ok()?;
    // The IMF-fixdate year is four digits, and a date before the epoch or beyond the calendar's
    // reasonable range has no delay this crate can carry.
    if !(1970..=9999).contains(&year) {
        return None;
    }
    let mut clock = parts.next()?.split(':');
    let hour = clock.next()?.parse::<i64>().ok()?;
    let minute = clock.next()?.parse::<i64>().ok()?;
    let second = clock.next()?.parse::<i64>().ok()?;
    if clock.next().is_some() || parts.next() != Some("GMT") || parts.next().is_some() {
        return None;
    }
    if !(1..=31).contains(&day) || !(0..24).contains(&hour) || !(0..60).contains(&minute) {
        return None;
    }
    if !(0..61).contains(&second) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    let seconds = days
        .checked_mul(86_400)?
        .checked_add(hour * 3_600 + minute * 60 + second)?;
    u64::try_from(seconds).ok()?.checked_mul(1_000)
}

/// Days since 1970-01-01 for a civil date, by way of a 400-year era.
///
/// The arithmetic is Howard Hinnant's, which is the shortest version that is right for every date
/// rather than only for the ones a test happened to pick.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let month_prime = (month + 9) % 12;
    let day_of_year = (153 * month_prime + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// A transport failure, as one of this crate's kinds.
///
/// A timeout is the caller's deadline, a payload that would not decode is unusable, and anything
/// else is unavailable. An unclassifiable failure gets no invented kind because dashboards group on
/// kinds: a one-off kind would hide the failure from the group a caller already watches.
pub(crate) fn transport(error: reqwest::Error) -> Error {
    let kind = if error.is_timeout() {
        ErrorKind::Timeout
    } else if error.is_decode() {
        ErrorKind::Unusable
    } else {
        ErrorKind::Unavailable
    };
    Error::new(kind, error.to_string())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "a test asserts, so a panic is how it reports the failure"
    )]

    use std::io::{Read, Write};
    use std::net::TcpListener;

    use reqwest::header::HeaderValue;

    use super::*;

    fn direct_client() -> reqwest::Client {
        reqwest::Client::builder().no_proxy().build().unwrap()
    }

    #[test]
    fn a_base_url_and_resource_path_have_exactly_one_slash_between_them() {
        for base_url in [
            "https://gateway.internal/v1",
            "https://gateway.internal/v1/",
        ] {
            assert_eq!(
                endpoint_url(base_url, "messages", None),
                "https://gateway.internal/v1/messages"
            );
        }
    }

    #[test]
    fn an_api_version_is_a_query_parameter_rather_than_a_path_segment() {
        assert_eq!(
            endpoint_url(
                "https://gateway.internal/v1/",
                "responses",
                Some("2026-01-01")
            ),
            "https://gateway.internal/v1/responses?api-version=2026-01-01"
        );
    }

    #[test]
    fn a_whole_call_carries_the_deadline_and_a_stream_carries_none() {
        // `Request` exposes the deadline it will use, so the rule that keeps a healthy stream open is
        // checked rather than remembered.
        let timeout = Duration::from_secs(7);
        let client = Client::new(timeout).unwrap();
        let url = "https://example.com/messages".to_owned();
        let whole = client.post(url.clone(), false).build().unwrap();
        assert_eq!(whole.timeout(), Some(&timeout));

        let streamed = client.post(url, true).build().unwrap();
        assert_eq!(streamed.timeout(), None, "a stream has no total deadline");
    }

    #[test]
    fn an_unreadable_response_header_is_absent_rather_than_lossy() {
        let mut headers = HeaderMap::new();
        headers.insert("retry-after", HeaderValue::from_static("7"));
        assert_eq!(header(&headers, "retry-after").as_deref(), Some("7"));

        headers.insert("retry-after", HeaderValue::from_bytes(b"\xff").unwrap());
        assert_eq!(header(&headers, "retry-after"), None);
        assert_eq!(header(&headers, "missing"), None);
    }

    #[test]
    fn the_request_id_is_read_under_either_name_the_hosts_use() {
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "gw-1".parse().unwrap());
        assert_eq!(request_id(&headers).as_deref(), Some("gw-1"));

        headers.insert("request-id", "vendor-1".parse().unwrap());
        assert_eq!(
            request_id(&headers).as_deref(),
            Some("vendor-1"),
            "the vendor's own name wins when both are present"
        );
    }

    #[tokio::test]
    async fn an_unclassifiable_reqwest_failure_is_unavailable() {
        let error = direct_client().get("not a URL").send().await.unwrap_err();
        assert!(!error.is_timeout() && !error.is_decode());
        let error = transport(error);
        assert_eq!(error.kind, ErrorKind::Unavailable);
        assert!(!error.message.is_empty());
    }

    #[tokio::test]
    async fn a_response_that_cannot_be_decoded_is_unusable() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0; 1024];
            let _ = stream.read(&mut request).unwrap();
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nContent-Type: application/json\r\nConnection: close\r\n\r\nno!",
                )
                .unwrap();
        });

        let error = direct_client()
            .get(format!("http://{address}"))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap_err();
        assert!(error.is_decode());
        assert_eq!(transport(error).kind, ErrorKind::Unusable);
        server.join().unwrap();
    }

    #[tokio::test]
    async fn a_stream_that_never_sends_headers_is_bounded_by_the_timeout() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (_stream, _) = listener.accept().await.unwrap();
            std::future::pending::<()>().await;
        });
        let timeout = Duration::from_millis(50);
        let client = Client::new(timeout).unwrap();
        let builder = client.post(format!("http://{address}/stream"), true);
        let started = std::time::Instant::now();
        let error = client.send(builder, true).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Timeout);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the header wait was not bounded by the configured timeout"
        );
        server.abort();
    }

    #[tokio::test]
    async fn a_redirect_answer_is_not_followed() {
        let target = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let target_address = target.local_addr().unwrap();
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_address = origin.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = tokio::io::AsyncReadExt::read(&mut stream, &mut request).await;
            let answer = format!(
                "HTTP/1.1 302 Found\r\nlocation: http://{target_address}/\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            );
            let _ = tokio::io::AsyncWriteExt::write_all(&mut stream, answer.as_bytes()).await;
        });
        let client = Client::new(Duration::from_secs(5)).unwrap();
        let builder = client.post(format!("http://{origin_address}/"), false);
        let response = client.send(builder, false).await.unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::FOUND);
        server.await.unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(200), target.accept())
                .await
                .is_err(),
            "the redirect target was dialled"
        );
    }

    #[tokio::test]
    async fn a_reqwest_deadline_is_a_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (_stream, _) = listener.accept().unwrap();
            std::thread::sleep(Duration::from_millis(100));
        });

        let error = direct_client()
            .get(format!("http://{address}"))
            .timeout(Duration::from_millis(10))
            .send()
            .await
            .unwrap_err();
        assert!(error.is_timeout());
        assert_eq!(transport(error).kind, ErrorKind::Timeout);
        server.join().unwrap();
    }

    #[test]
    fn a_retry_after_in_seconds_is_a_delay() {
        assert_eq!(retry_after_millis("7", 0), Some(7_000));
        assert_eq!(retry_after_millis(" 0 ", 12_345), Some(0));
    }

    #[test]
    fn a_retry_after_as_a_date_is_the_difference_from_the_clock_it_was_given() {
        // The example date from RFC 7231, 784111777 seconds after the epoch. A date-shaped header is
        // as legal as a number of seconds, so reading only one form would turn a host's delay into
        // "no delay" and let a caller retry on its own schedule.
        let now = 784_111_777_000;
        assert_eq!(
            retry_after_millis("Sun, 06 Nov 1994 08:49:37 GMT", now - 5_000),
            Some(5_000)
        );
        // A date already past is a delay of nothing, not an error and not a negative number.
        assert_eq!(
            retry_after_millis("Sun, 06 Nov 1994 08:49:37 GMT", now + 60_000),
            Some(0)
        );
    }

    #[test]
    fn a_retry_after_that_cannot_fit_reports_no_delay() {
        // A huge number of seconds or an extreme year must not wrap the multiplication or saturate
        // into a delay nobody meant. `None` is the absence of a delay, not "retry immediately".
        assert_eq!(retry_after_millis("18446744073709551615", 0), None);
        for date in [
            "Sun, 06 Nov 99999 08:49:37 GMT",
            "Sun, 06 Nov 10000 08:49:37 GMT",
            "Sun, 06 Nov 1969 08:49:37 GMT",
            "Sun, 06 Nov 99999999999999999999 08:49:37 GMT",
        ] {
            assert_eq!(retry_after_millis(date, 0), None, "{date:?}");
        }
        // The top of the bounded range still fits milliseconds in u64.
        assert!(
            retry_after_millis("Fri, 31 Dec 9999 23:59:59 GMT", 0).is_some(),
            "a four-digit year inside the range is a legal date"
        );
    }

    #[test]
    fn a_header_this_crate_does_not_understand_reports_no_delay_rather_than_zero() {
        // Zero would read as "retry now", which is a claim; `None` is the absence of one.
        for value in [
            "",
            "soon",
            "Sunday, 06-Nov-94 08:49:37 GMT",
            "Sun 06 Nov 1994",
        ] {
            assert_eq!(retry_after_millis(value, 0), None, "{value:?}");
        }
    }

    #[test]
    fn the_date_arithmetic_agrees_with_dates_before_the_epoch() {
        // A negative second count exercises the era branch, which is where a hand-written calendar
        // usually goes wrong.
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(1969, 12, 31), -1);
        assert_eq!(days_from_civil(2000, 3, 1), 11_017);
        assert_eq!(days_from_civil(1600, 1, 1), -135_140);
    }

    #[tokio::test]
    async fn a_declared_response_length_above_the_limit_is_refused_before_reading() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1024\r\nConnection: close\r\n\r\n")
                .await;
            tokio::time::sleep(Duration::from_millis(100)).await;
        });

        let response = direct_client()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();
        let error = read_limited(response, 16).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{error}");
        assert_eq!(error.field.as_deref(), Some("body"));
        assert!(
            error.message.contains("1024") && error.message.contains("16"),
            "{error:?}"
        );
        server.abort();
    }

    #[tokio::test]
    async fn a_response_body_that_never_arrives_is_bounded_by_its_deadline() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let _ = stream
                .write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 100\r\nConnection: close\r\n\r\n")
                .await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        });

        let response = direct_client()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();
        let started = std::time::Instant::now();
        let error = body_text_within(response, Duration::from_millis(50))
            .await
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Timeout, "{error}");
        assert_eq!(error.field.as_deref(), Some("body"));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the body wait was not bounded by the call's deadline"
        );
        server.abort();
    }

    #[tokio::test]
    async fn a_response_body_without_a_length_is_bounded_while_reading() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = stream.read(&mut request).await;
            let mut answer = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_vec();
            answer.extend_from_slice(&[b'x'; 64]);
            let _ = stream.write_all(&answer).await;
        });

        let response = direct_client()
            .get(format!("http://{address}/"))
            .send()
            .await
            .unwrap();
        let error = read_limited(response, 16).await.unwrap_err();
        assert_eq!(error.kind, ErrorKind::Unusable, "{error}");
        assert!(
            error.message.contains("16") && error.message.contains("exceeded"),
            "{error:?}"
        );
        server.abort();
    }
}
