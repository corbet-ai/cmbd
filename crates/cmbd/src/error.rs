// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

use std::fmt;

/// Errors of the cmbd crates.
#[derive(Debug)]
pub enum Error {
    /// Two vectors cannot be compared; the string says why.
    Incompatible(String),
    /// A requested width, format or prompt is not offered by the model.
    Unsupported(String),
    /// The backend failed (network, runtime, malformed answer).
    Backend(String),
    /// A cost meter refused the call before it was made.
    Denied(String),
    /// Bytes do not parse as a vector or a vector file.
    Format(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (kind, msg) = match self {
            Error::Incompatible(m) => ("incompatible vectors", m),
            Error::Unsupported(m) => ("unsupported", m),
            Error::Backend(m) => ("backend", m),
            Error::Denied(m) => ("denied by meter", m),
            Error::Format(m) => ("format", m),
        };
        write!(f, "{kind}: {msg}")
    }
}

impl std::error::Error for Error {}
