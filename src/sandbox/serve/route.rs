use std::collections::btree_map::Entry;
use std::sync::{Arc, Mutex as StdMutex};

use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::{Bytes, Incoming};
use hyper::header::{ALLOW, AUTHORIZATION, CONTENT_TYPE, RETRY_AFTER, WWW_AUTHENTICATE};
use hyper::{Method, Request, Response, StatusCode};
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::super::backend::PAGE_BYTES;
use super::super::proto::{
    BoundaryAnswer, BoundaryRequest, CapabilityReport, Credential, Failure, OutputPage,
    PROTOCOL_HEADER, PROTOCOL_VERSION, SessionAnswer, SessionRequest, SessionState,
};
use super::state::{Boundary, Ending, Served, watch_exit};
use super::{Identity, State};
use crate::error::{Error, ErrorKind, Result};
use crate::sandbox::{Backend, Confine, Session, SessionManager};

/// The most of a request body this endpoint holds before it refuses the request.
const BODY_LIMIT: usize = 1024 * 1024;

/// What a capabilities report names as its host; `Backend` carries no name of its own.
pub(super) const HOST: &str = concat!("purr-kit/", env!("CARGO_PKG_VERSION"));

/// The answer to one request.
pub(super) async fn answer<B: Backend + 'static>(
    request: Request<Incoming>,
    state: Arc<State<B>>,
    identity: Identity,
) -> Response<Full<Bytes>> {
    let path = request.uri().path().to_owned();
    let query = request.uri().query().unwrap_or_default().to_owned();
    let Some(route) = Route::parse(&path) else {
        return failure(&Error::not_found(format!(
            "{path} is not a route this endpoint answers"
        )));
    };
    if !matches!(route, Route::Health) {
        if let Err(error) = check_protocol(request.headers()) {
            return failure(&error);
        }
        if let Err(error) = check_credential(&state.credential, request.headers()) {
            // 401 rather than 403: the caller has not proved who it is yet, so the answer says how.
            return failure_at(StatusCode::UNAUTHORIZED, &error);
        }
    }
    match route {
        Route::Health => {
            if request.method() != Method::GET {
                return method_not_allowed(&path, "GET");
            }
            empty(StatusCode::OK)
        }
        Route::Capabilities => {
            if request.method() != Method::GET {
                return method_not_allowed(&path, "GET");
            }
            json(
                StatusCode::OK,
                &CapabilityReport::new(HOST, state.sandbox.capabilities()),
            )
        }
        Route::Boundaries => {
            if request.method() != Method::POST {
                return method_not_allowed(&path, "POST");
            }
            open_boundary(request, state, &identity).await
        }
        Route::Boundary(id) => {
            if request.method() != Method::DELETE {
                return method_not_allowed(&path, "DELETE");
            }
            close_boundary(id, state, &identity).await
        }
        Route::Sessions(boundary) => {
            if request.method() != Method::POST {
                return method_not_allowed(&path, "POST");
            }
            start_session(boundary, request, state, &identity).await
        }
        Route::Input(boundary, id) => {
            if request.method() != Method::POST {
                return method_not_allowed(&path, "POST");
            }
            session_input(boundary, id, request, state, &identity).await
        }
        Route::InputClose(boundary, id) => {
            if request.method() != Method::POST {
                return method_not_allowed(&path, "POST");
            }
            session_input_close(boundary, id, state, &identity).await
        }
        Route::Output(boundary, id) => {
            if request.method() != Method::GET {
                return method_not_allowed(&path, "GET");
            }
            session_output(boundary, id, &query, state, &identity).await
        }
        Route::Terminate(boundary, id) => {
            if request.method() != Method::POST {
                return method_not_allowed(&path, "POST");
            }
            session_terminate(boundary, id, state, &identity).await
        }
        Route::Session(boundary, id) => {
            if request.method() == Method::GET {
                session_state(boundary, id, state, &identity).await
            } else if request.method() == Method::DELETE {
                close_session(boundary, id, state, &identity).await
            } else {
                method_not_allowed(&path, "GET, DELETE")
            }
        }
    }
}

/// The routes the protocol names, as one path shape each.
enum Route<'a> {
    Health,
    Capabilities,
    Boundaries,
    Boundary(&'a str),
    Sessions(&'a str),
    Input(&'a str, &'a str),
    InputClose(&'a str, &'a str),
    Output(&'a str, &'a str),
    Terminate(&'a str, &'a str),
    Session(&'a str, &'a str),
}

impl<'a> Route<'a> {
    fn parse(path: &'a str) -> Option<Self> {
        // One leading and one trailing slash are allowed; an empty segment inside the path is not
        // collapsed away, because `/v1/boundaries//sessions` names no route this endpoint answers.
        let path = path.strip_prefix('/').unwrap_or(path);
        let path = path.strip_suffix('/').unwrap_or(path);
        if path.is_empty() {
            return None;
        }
        let mut segments = Vec::new();
        for segment in path.split('/') {
            if segment.is_empty() {
                return None;
            }
            segments.push(segment);
        }
        Some(match segments.as_slice() {
            ["healthz"] => Self::Health,
            ["v1", "capabilities"] => Self::Capabilities,
            ["v1", "boundaries"] => Self::Boundaries,
            ["v1", "boundaries", id] => Self::Boundary(id),
            ["v1", "boundaries", boundary, "sessions"] => Self::Sessions(boundary),
            ["v1", "boundaries", boundary, "sessions", id, "input"] => Self::Input(boundary, id),
            [
                "v1",
                "boundaries",
                boundary,
                "sessions",
                id,
                "input",
                "close",
            ] => Self::InputClose(boundary, id),
            ["v1", "boundaries", boundary, "sessions", id, "output"] => Self::Output(boundary, id),
            ["v1", "boundaries", boundary, "sessions", id, "terminate"] => {
                Self::Terminate(boundary, id)
            }
            ["v1", "boundaries", boundary, "sessions", id] => Self::Session(boundary, id),
            _ => return None,
        })
    }
}

fn check_protocol(headers: &hyper::HeaderMap) -> Result<()> {
    let asked = headers
        .get(PROTOCOL_HEADER)
        .and_then(|value| value.to_str().ok());
    match asked.map(str::trim).map(str::parse::<u32>) {
        Some(Ok(PROTOCOL_VERSION)) => Ok(()),
        Some(Ok(version)) => Err(Error::new(
            ErrorKind::Conflict,
            format!("this endpoint speaks protocol {PROTOCOL_VERSION}, and the request asked for {version}"),
        )
        .at("protocol")),
        _ => Err(Error::new(
            ErrorKind::Conflict,
            format!("every request must carry {PROTOCOL_HEADER}: {PROTOCOL_VERSION}"),
        )
        .at("protocol")),
    }
}

fn check_credential(credential: &Credential, headers: &hyper::HeaderMap) -> Result<()> {
    let Credential::Bearer(expected) = credential else {
        return Ok(());
    };
    match bearer(headers) {
        Some(presented) if same_token(presented, expected) => Ok(()),
        _ => Err(Error::denied("this endpoint requires a bearer token").at("authorization")),
    }
}

fn bearer(headers: &hyper::HeaderMap) -> Option<&str> {
    let value = headers.get(AUTHORIZATION)?.to_str().ok()?;
    let (scheme, token) = value.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then_some(token)
}

/// Compare the bytes in full, folding the difference rather than leaving early, so the time taken
/// does not say where the first wrong byte is. Lengths still have to match before there is anything
/// to compare, which is a fact about the token rather than about the comparison.
fn same_token(presented: &str, expected: &str) -> bool {
    let (presented, expected) = (presented.as_bytes(), expected.as_bytes());
    if presented.len() != expected.len() {
        return false;
    }
    presented
        .iter()
        .zip(expected)
        .fold(0u8, |difference, (left, right)| difference | (left ^ right))
        == 0
}

async fn open_boundary<B: Backend + 'static>(
    request: Request<Incoming>,
    state: Arc<State<B>>,
    identity: &Identity,
) -> Response<Full<Bytes>> {
    let BoundaryRequest { confine, id } = match decode(request).await {
        Ok(value) => value,
        Err(refusal) => return refusal.response(),
    };
    if let Err(error) = confine.validate() {
        return failure(&error);
    }
    if let Some(id) = &id
        && let Err(error) = check_id(id)
    {
        return failure(&error);
    }
    // An id that is already open is refused before the backend is asked, so a conflict does not open
    // a manager only to close it. The check is repeated under the lock after opening because another
    // request can claim the same id while this one is awaiting the backend.
    if let Some(id) = &id {
        let boundaries = state.boundaries.lock().await;
        if boundaries.contains_key(id) {
            return failure(&boundary_already_open(id));
        }
    }
    let manager = match state.sandbox.open(&confine).await {
        Ok(manager) => manager,
        Err(error) => return failure(&error),
    };
    let mut boundaries = state.boundaries.lock().await;
    let id = match id {
        Some(id) if boundaries.contains_key(&id) => {
            drop(boundaries);
            let _ = manager.close().await;
            return failure(&boundary_already_open(&id));
        }
        Some(id) => id,
        None => loop {
            let candidate = state.next_id();
            if !boundaries.contains_key(&candidate) {
                break candidate;
            }
        },
    };
    boundaries.insert(
        id.clone(),
        Boundary {
            manager,
            confine,
            owner: identity.clone(),
        },
    );
    json(StatusCode::OK, &BoundaryAnswer { id })
}

async fn close_boundary<B: Backend + 'static>(
    id: &str,
    state: Arc<State<B>>,
    identity: &Identity,
) -> Response<Full<Bytes>> {
    // Both maps are held, boundaries then sessions as every route takes them, so a reopen of the same
    // id cannot register a new session between removing the boundary and clearing its old sessions.
    let boundary = {
        let mut boundaries = state.boundaries.lock().await;
        let Entry::Occupied(entry) = boundaries.entry(id.to_owned()) else {
            return failure(&not_found_boundary(id));
        };
        if let Err(error) = check_owner(entry.get(), identity, id) {
            return failure(&error);
        }
        let boundary = entry.remove();
        let mut sessions = state.sessions.lock().await;
        sessions.retain(|_, served| served.boundary.as_str() != id);
        boundary
    };
    match boundary.manager.close().await {
        Ok(()) => empty(StatusCode::NO_CONTENT),
        Err(error) => failure(&error),
    }
}

async fn start_session<B: Backend + 'static>(
    boundary: &str,
    request: Request<Incoming>,
    state: Arc<State<B>>,
    identity: &Identity,
) -> Response<Full<Bytes>> {
    let SessionRequest { mut spec } = match decode(request).await {
        Ok(value) => value,
        Err(refusal) => return refusal.response(),
    };
    let (manager, confine) = {
        let boundaries = state.boundaries.lock().await;
        let Some(open) = boundaries.get(boundary) else {
            return failure(&not_found_boundary_at(boundary, "boundary"));
        };
        if let Err(error) = check_owner(open, identity, boundary) {
            return failure(&error);
        }
        (Arc::clone(&open.manager), open.confine.clone())
    };
    if !spec.id.is_empty()
        && let Err(error) = check_id(&spec.id)
    {
        return failure(&error);
    }
    if widens(&confine, &spec) {
        return failure(
            &Error::new(
                ErrorKind::Conflict,
                "the session spec asks for more than its boundary allows",
            )
            .at("spec.options"),
        );
    }
    let id = {
        let sessions = state.sessions.lock().await;
        if spec.id.is_empty() {
            loop {
                let candidate = state.next_id();
                if !sessions.contains_key(&candidate) {
                    break candidate;
                }
            }
        } else {
            spec.id.clone()
        }
    };
    spec.id.clone_from(&id);
    let session: Arc<dyn Session> = match manager.start(spec).await {
        Ok(session) => Arc::from(session),
        Err(error) => return failure(&error),
    };
    let pid = session.pid();
    let ending = Arc::new(StdMutex::new(None));

    // The boundary may have been closed and reopened while the process was being started: a close
    // removes its entry before awaiting `close`, so the id can already belong to somebody else. The
    // comparison is with the manager that was authorized, not with the owner — the same identity
    // reopening a boundary is a new boundary, and a process started under the old one must not join
    // it. Registering under a replaced id would hand the new owner the old owner's process, because
    // a session's owner is read through the boundary it lives in.
    //
    // Both maps are held, in the order `boundaries` then `sessions` that every route takes them, so
    // neither a close nor a competing start can slip between the comparison and the registration.
    let boundaries = state.boundaries.lock().await;
    let mut sessions = state.sessions.lock().await;
    // An id whose session has ended is free again, as it is in process: a host prunes an ended session
    // before it starts the next one, so a caller that retries under the same id must not be refused
    // here for a session that is already over.
    let replaced = !boundaries
        .get(boundary)
        .is_some_and(|open| Arc::ptr_eq(&open.manager, &manager));
    // The watcher records an ending asynchronously, so its slot can still be empty just after the
    // process ended. Ask the session's own `wait` whether the exit is already known instead of
    // refusing a new session for an id the manager has already accepted as free.
    let taken = sessions
        .get(&id)
        .is_some_and(|open| open.ending().is_none() && !has_ended(open.session.as_ref()));
    if replaced || taken {
        drop(sessions);
        drop(boundaries);
        let _ = session.close().await;
        return failure(&if replaced {
            Error::new(
                ErrorKind::Conflict,
                format!(
                    "boundary {boundary:?} was closed while its session was being started, so the session was closed rather than attached to the boundary that replaced it"
                ),
            )
            .at("boundary")
        } else {
            Error::new(
                ErrorKind::Conflict,
                format!("session {id:?} is already open"),
            )
            .at("id")
        });
    }
    sessions.insert(
        id.clone(),
        Served {
            boundary: boundary.to_owned(),
            owner: identity.clone(),
            manager: Arc::clone(&manager),
            session: Arc::clone(&session),
            pid,
            ending: Arc::clone(&ending),
        },
    );
    drop(sessions);
    drop(boundaries);
    watch_exit(Arc::downgrade(&state), session, ending);
    json(StatusCode::OK, &SessionAnswer { id, pid })
}

async fn session_input<B: Backend + 'static>(
    boundary: &str,
    id: &str,
    request: Request<Incoming>,
    state: Arc<State<B>>,
    identity: &Identity,
) -> Response<Full<Bytes>> {
    let Some(found) = find(&state, boundary, id).await else {
        return not_found_session(boundary, id);
    };
    if let Err(error) = owns(&state, &found, boundary, identity).await {
        return failure(&error);
    }
    let bytes = match read_body(request).await {
        Ok(bytes) => bytes,
        Err(refusal) => return refusal.response(),
    };
    match found.session.write(&bytes).await {
        Ok(()) => empty(StatusCode::NO_CONTENT),
        Err(error) => failure(&error),
    }
}

async fn session_input_close<B: Backend + 'static>(
    boundary: &str,
    id: &str,
    state: Arc<State<B>>,
    identity: &Identity,
) -> Response<Full<Bytes>> {
    let Some(found) = find(&state, boundary, id).await else {
        return not_found_session(boundary, id);
    };
    if let Err(error) = owns(&state, &found, boundary, identity).await {
        return failure(&error);
    }
    match found.session.close_input().await {
        Ok(()) => empty(StatusCode::NO_CONTENT),
        Err(error) => failure(&error),
    }
}

async fn session_output<B: Backend + 'static>(
    boundary: &str,
    id: &str,
    query: &str,
    state: Arc<State<B>>,
    identity: &Identity,
) -> Response<Full<Bytes>> {
    let Some(found) = find(&state, boundary, id).await else {
        return not_found_session(boundary, id);
    };
    if let Err(error) = owns(&state, &found, boundary, identity).await {
        return failure(&error);
    }
    let after = match number(query, "after") {
        Ok(value) => value.unwrap_or(0),
        Err(error) => return failure(&error),
    };
    let max = match number(query, "max") {
        Ok(value) => value.unwrap_or(PAGE_BYTES as u64).min(PAGE_BYTES as u64) as usize,
        Err(error) => return failure(&error),
    };
    match found.session.read(after, max).await {
        Ok(output) => match OutputPage::encode(output) {
            Ok(page) => json(StatusCode::OK, &page),
            Err(error) => failure(&error),
        },
        Err(error) => failure(&error),
    }
}

async fn session_terminate<B: Backend + 'static>(
    boundary: &str,
    id: &str,
    state: Arc<State<B>>,
    identity: &Identity,
) -> Response<Full<Bytes>> {
    let Some(found) = find(&state, boundary, id).await else {
        return not_found_session(boundary, id);
    };
    if let Err(error) = owns(&state, &found, boundary, identity).await {
        return failure(&error);
    }
    match found.session.terminate().await {
        Ok(()) => empty(StatusCode::NO_CONTENT),
        Err(error) => failure(&error),
    }
}

async fn session_state<B: Backend + 'static>(
    boundary: &str,
    id: &str,
    state: Arc<State<B>>,
    identity: &Identity,
) -> Response<Full<Bytes>> {
    let Some(found) = find(&state, boundary, id).await else {
        return not_found_session(boundary, id);
    };
    if let Err(error) = owns(&state, &found, boundary, identity).await {
        return failure(&error);
    }
    let (running, exit, failure) = match found.ending {
        None => (true, None, None),
        Some(Ending::Exit(exit)) => (false, Some(exit), None),
        Some(Ending::Failed(error)) => (
            false,
            None,
            Some(crate::sandbox::proto::Failure::from_error(&error)),
        ),
    };
    json(
        StatusCode::OK,
        &SessionState {
            id: id.to_owned(),
            pid: found.pid,
            running,
            exit,
            failure,
        },
    )
}

async fn close_session<B: Backend + 'static>(
    boundary: &str,
    id: &str,
    state: Arc<State<B>>,
    identity: &Identity,
) -> Response<Full<Bytes>> {
    let Some(found) = find(&state, boundary, id).await else {
        return not_found_session(boundary, id);
    };
    if let Err(error) = owns(&state, &found, boundary, identity).await {
        return failure(&error);
    }
    let session = found.session;
    match session.close().await {
        Ok(()) => {
            // Removed only when the key still names this session: closing is awaited, and an id
            // whose session ended is free again, so a start can have replaced this one while the
            // close was in flight. Removing by id alone would then drop the newcomer's handle and
            // leave its process running with nothing that could end it.
            let mut sessions = state.sessions.lock().await;
            if sessions
                .get(id)
                .is_some_and(|open| Arc::ptr_eq(&open.session, &session))
            {
                sessions.remove(id);
                return empty(StatusCode::NO_CONTENT);
            }
            if sessions.contains_key(id) {
                return failure(
                    &Error::new(
                        ErrorKind::Conflict,
                        format!("session {id:?} was replaced while its close was in flight"),
                    )
                    .at("id"),
                );
            }
            empty(StatusCode::NO_CONTENT)
        }
        Err(error) => failure(&error),
    }
}

/// A session the endpoint recorded, with the owner stamped when it was registered.
struct Found {
    session: Arc<dyn Session>,
    boundary: String,
    owner: Identity,
    manager: Arc<dyn SessionManager>,
    pid: Option<u32>,
    ending: Option<Ending>,
}

async fn find<B: Backend + 'static>(state: &State<B>, boundary: &str, id: &str) -> Option<Found> {
    let sessions = state.sessions.lock().await;
    let served = sessions.get(id)?;
    // The boundary in the route is part of the address: an id reused by another boundary must not
    // resolve through an old boundary's path, even for the same identity.
    if served.boundary.as_str() != boundary {
        return None;
    }
    Some(Found {
        session: Arc::clone(&served.session),
        boundary: served.boundary.clone(),
        owner: served.owner.clone(),
        manager: Arc::clone(&served.manager),
        pid: served.pid,
        ending: served.ending(),
    })
}

/// Refuse a boundary another identity opened.
///
/// The caller passes the entry it read rather than an id, so the owner checked is the boundary's
/// owner. Which id was missing, and in which field, stays the route's own answer: a helper guessing
/// it would be a second spelling of the same refusal.
fn check_owner(boundary: &Boundary, identity: &Identity, id: &str) -> Result<()> {
    if boundary.owner == *identity {
        return Ok(());
    }
    Err(Error::denied(format!("boundary {id:?} was opened by another identity")).at("id"))
}

/// Whether `identity` may act on a session through `boundary`, according to the authority stamped
/// at registration.
///
/// The boundary id is reusable, so ownership read through it after `find` is a race: a close
/// followed by another identity opening the same id would authorize the new owner for the old
/// session. The stamped boundary, owner and manager are the authority the session was registered
/// under: the route's boundary must be the one the session was registered in, the owner check
/// refuses another identity, and the manager pointer refuses a boundary reopened under the same id
/// even by the same identity.
async fn owns<B: Backend + 'static>(
    state: &State<B>,
    found: &Found,
    boundary: &str,
    identity: &Identity,
) -> Result<()> {
    if found.boundary.as_str() != boundary {
        return Err(not_found_session_error(boundary, found.session.id()));
    }
    if found.owner != *identity {
        return Err(Error::denied(format!(
            "session belongs to boundary {:?}, which another identity opened",
            found.boundary
        ))
        .at("id"));
    }
    let boundaries = state.boundaries.lock().await;
    match boundaries.get(boundary) {
        Some(open) if Arc::ptr_eq(&open.manager, &found.manager) => Ok(()),
        _ => Err(not_found_boundary(boundary)),
    }
}

/// Whether a session's exit is already known, without parking on one still running.
///
/// A first poll that is `Ready(Ok(_))` means the session has ended; a pending poll is dropped
/// rather than awaited, so a duplicate id that is genuinely still running still conflicts. A
/// ready error is left for the background watcher to record as a failure: treating it as an
/// ending here would let a transient wait failure replace a session that may still be running.
///
/// The poll is one synchronous poll with a no-op waker and never awaits, so the caller's locks are
/// held for a single poll and not across an I/O wait. A remote session's first poll starts its
/// state request and therefore stays pending until the watcher records the ending; that lag fails
/// safe by refusing reuse briefly instead of letting a duplicate replace a running session.
fn has_ended(session: &dyn Session) -> bool {
    use std::task::{Context, Poll, Waker};

    let mut wait = session.wait();
    let mut context = Context::from_waker(Waker::noop());
    matches!(wait.as_mut().poll(&mut context), Poll::Ready(Ok(_)))
}

fn not_found_boundary(id: &str) -> Error {
    not_found_boundary_at(id, "id")
}

fn boundary_already_open(id: &str) -> Error {
    Error::new(
        ErrorKind::Conflict,
        format!("boundary {id:?} is already open"),
    )
    .at("id")
}

fn not_found_boundary_at(id: &str, field: &str) -> Error {
    Error::not_found(format!("boundary {id:?} is not open")).at(field)
}

/// Whether a session spec asks its boundary for anything the boundary does not allow.
///
/// Only the fields a spec can raise are copied onto the boundary and the result is checked in the one
/// direction a change may move; a field the spec leaves alone inherits the boundary's ceiling.
fn widens(boundary: &Confine, spec: &crate::sandbox::SessionSpec) -> bool {
    let mut asked = boundary.clone();
    if let Some(timeout) = spec.options.timeout_millis {
        asked.exec.timeout_millis = Some(timeout);
    }
    let resources = &spec.options.resources;
    if resources.cpu_millicores != 0 {
        asked.resources.cpu_millicores = resources.cpu_millicores;
    }
    if resources.memory_bytes.is_some() {
        asked.resources.memory_bytes = resources.memory_bytes;
    }
    if resources.disk_bytes.is_some() {
        asked.resources.disk_bytes = resources.disk_bytes;
    }
    if resources.max_output_bytes.is_some() {
        asked.resources.max_output_bytes = resources.max_output_bytes;
    }
    !boundary.narrows_to(&asked)
}

/// An id has to be one path segment, or the URL that names it and the id mean different things.
fn check_id(id: &str) -> Result<()> {
    let allowed = id
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'));
    if id.is_empty() || id.len() > 128 || !allowed || id == "." || id == ".." {
        return Err(Error::invalid(
            "an id must be one path segment of letters, digits, '-', '_' or '.'",
        )
        .at("id"));
    }
    Ok(())
}

fn number(query: &str, name: &str) -> Result<Option<u64>> {
    for pair in query.split('&') {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        if key != name {
            continue;
        }
        return value.parse::<u64>().map(Some).map_err(|_| {
            Error::invalid(format!(
                "{name} must be a decimal number, and {value:?} is not"
            ))
            .at(name)
        });
    }
    Ok(None)
}

/// Why a request body did not become a value, and the answer that says so.
enum Refusal {
    TooLarge,
    Broken,
    Malformed(String),
}

impl Refusal {
    fn response(self) -> Response<Full<Bytes>> {
        match self {
            Self::TooLarge => {
                let error = Error::invalid(format!(
                    "the request body is larger than the {BODY_LIMIT} bytes this endpoint holds"
                ))
                .at("body");
                failure_at(StatusCode::PAYLOAD_TOO_LARGE, &error)
            }
            Self::Broken => {
                failure(&Error::invalid("the request body could not be read").at("body"))
            }
            Self::Malformed(detail) => failure(
                &Error::invalid(format!(
                    "the request body is not the expected shape: {detail}"
                ))
                .at("body"),
            ),
        }
    }
}

async fn read_body(request: Request<Incoming>) -> std::result::Result<Bytes, Refusal> {
    match Limited::new(request.into_body(), BODY_LIMIT)
        .collect()
        .await
    {
        Ok(collected) => Ok(collected.to_bytes()),
        Err(error) if error.downcast_ref::<LengthLimitError>().is_some() => Err(Refusal::TooLarge),
        Err(_) => Err(Refusal::Broken),
    }
}

async fn decode<T: DeserializeOwned>(
    request: Request<Incoming>,
) -> std::result::Result<T, Refusal> {
    let bytes = read_body(request).await?;
    serde_json::from_slice(&bytes).map_err(|error| Refusal::Malformed(error.to_string()))
}

fn status_for(kind: ErrorKind) -> StatusCode {
    match kind {
        ErrorKind::Invalid | ErrorKind::Cancelled => StatusCode::BAD_REQUEST,
        ErrorKind::Denied => StatusCode::FORBIDDEN,
        ErrorKind::NotFound | ErrorKind::UnknownModel => StatusCode::NOT_FOUND,
        ErrorKind::Conflict => StatusCode::CONFLICT,
        ErrorKind::Budget => StatusCode::TOO_MANY_REQUESTS,
        ErrorKind::Unavailable => StatusCode::SERVICE_UNAVAILABLE,
        ErrorKind::Timeout => StatusCode::GATEWAY_TIMEOUT,
        ErrorKind::Truncated => StatusCode::BAD_GATEWAY,
        ErrorKind::Unusable | ErrorKind::Unsupported => StatusCode::UNPROCESSABLE_ENTITY,
        ErrorKind::Internal => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn not_found_session(boundary: &str, id: &str) -> Response<Full<Bytes>> {
    failure(&not_found_session_error(boundary, id))
}

fn not_found_session_error(boundary: &str, id: &str) -> Error {
    Error::not_found(format!(
        "session {id:?} is not open in boundary {boundary:?}"
    ))
    .at("id")
}

fn method_not_allowed(path: &str, allowed: &str) -> Response<Full<Bytes>> {
    let error = Error::invalid(format!("{path} answers {allowed}")).at("method");
    let mut response = failure_at(StatusCode::METHOD_NOT_ALLOWED, &error);
    if let Ok(value) = hyper::header::HeaderValue::from_str(allowed) {
        response.headers_mut().insert(ALLOW, value);
    }
    response
}

fn failure(error: &Error) -> Response<Full<Bytes>> {
    failure_at(status_for(error.kind), error)
}

fn failure_at(status: StatusCode, error: &Error) -> Response<Full<Bytes>> {
    let mut response = json(status, &Failure::from_error(error));
    if status == StatusCode::UNAUTHORIZED {
        response.headers_mut().insert(
            WWW_AUTHENTICATE,
            hyper::header::HeaderValue::from_static("Bearer realm=\"purr-kit\""),
        );
    }
    if let Some(millis) = error.retry_after_millis
        && let Ok(value) = hyper::header::HeaderValue::from_str(&millis.div_ceil(1000).to_string())
    {
        response.headers_mut().insert(RETRY_AFTER, value);
    }
    response
}

fn json<T: Serialize>(status: StatusCode, value: &T) -> Response<Full<Bytes>> {
    let body = serde_json::to_vec(value)
        .map(Bytes::from)
        .unwrap_or_default();
    let mut response = Response::new(Full::new(body));
    *response.status_mut() = status;
    let headers = response.headers_mut();
    headers.insert(
        hyper::header::HeaderName::from_static(PROTOCOL_HEADER),
        hyper::header::HeaderValue::from(PROTOCOL_VERSION),
    );
    headers.insert(
        CONTENT_TYPE,
        hyper::header::HeaderValue::from_static("application/json"),
    );
    response
}

fn empty(status: StatusCode) -> Response<Full<Bytes>> {
    let mut response = Response::new(Full::new(Bytes::new()));
    *response.status_mut() = status;
    response.headers_mut().insert(
        hyper::header::HeaderName::from_static(PROTOCOL_HEADER),
        hyper::header::HeaderValue::from(PROTOCOL_VERSION),
    );
    response
}
