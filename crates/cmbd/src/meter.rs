// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

use crate::Result;

/// Metered cost of a call. Workers AI reports it in the `cf-ai-neurons`
/// response header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost {
    pub neurons: f64,
}

/// Reserve-before, commit-after hook for backends that cost money or quota.
///
/// A caller with a budget ledger implements this: `reserve` takes the
/// estimate off the budget (or refuses with [`crate::Error::Denied`]),
/// `commit` replaces the estimate with the metered actual, `release` returns
/// the estimate when the call failed. cmbd does not depend on any ledger.
pub trait Meter: Send + Sync {
    fn reserve(&self, estimate: Cost) -> Result<()>;
    fn commit(&self, estimate: Cost, actual: Cost);
    fn release(&self, estimate: Cost);
}

/// A meter that allows everything and records nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoMeter;

impl Meter for NoMeter {
    fn reserve(&self, _: Cost) -> Result<()> {
        Ok(())
    }
    fn commit(&self, _: Cost, _: Cost) {}
    fn release(&self, _: Cost) {}
}
