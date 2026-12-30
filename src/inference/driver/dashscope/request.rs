//! One prepared native request: where it goes, what it carries, and which model it names.
//!
//! Every operation builds one of these before the transport sees it. The resource is chosen by the
//! operation's typed request, never by a model name or by the content a particular call carries; the
//! whole-call and stream paths therefore share one place that decides the URL and one place that
//! records what crossed the wire.

use serde_json::Value;

use super::config::Resource;
use crate::inference::{ModelRef, Warning};

/// A body ready for one native resource.
#[derive(Debug)]
pub(crate) struct Prepared {
    /// The resource this request posts to.
    pub(crate) resource: Resource,
    /// The JSON body.
    pub(crate) body: Value,
    /// The model the call resolved to, for an answer that does not name one back.
    pub(crate) model: ModelRef,
    /// Adjustments the request could not honour in full.
    pub(crate) warnings: Vec<Warning>,
}
