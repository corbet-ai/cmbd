// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The one place that decides which accelerator runs the model.
//!
//! [`select`] walks the [`plan`] for a request. For every accelerator it asks
//! the [`Backend`] whether it is compiled in and whether the machine has the
//! hardware, opens it, and runs the caller's `verify` function on the opened
//! [`Runner`] (the canary: a few texts whose vectors are known). The first one
//! that opens and verifies is chosen; everything before it is recorded in the
//! [`Selection`] with the reason. A failing or panicking accelerator is a
//! recorded attempt, never an error, unless the request was strict and
//! nothing was left to try.
//!
//! Nothing here knows about ONNX Runtime: tests drive it with fake backends.

use crate::device::{Accelerator, DeviceRequest, Platform, plan};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

/// Runs the model: token ids in, one native-width vector per sequence out.
pub trait Runner: Send + Sync {
    /// `batch` holds the token ids of each sequence (padding is the
    /// runner's business). Returns one raw sentence embedding per sequence.
    fn run(&self, batch: &[&[i64]]) -> Result<Vec<Vec<f32>>, String>;

    /// Finish and return the runtime's profile of every run so far (JSON), when
    /// profiling was asked for. Used to see which provider ran which node.
    fn end_profile(&self) -> Option<String> {
        None
    }
}

/// Whether the machine has the hardware an accelerator drives, as far as a
/// cheap look can tell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Presence {
    Present,
    Absent,
    /// Cannot be told without opening it (Windows adapters, most NPUs).
    Unknown,
}

/// What `select` needs from the machine and the runtime.
pub trait Backend {
    /// Whether this build and runtime can drive `a` at all (feature compiled
    /// in, execution provider present in the loaded ONNX Runtime).
    fn compiled(&self, a: Accelerator) -> bool;
    /// A cheap look for the hardware, without opening anything.
    fn presence(&self, a: Accelerator) -> Presence;
    /// Open the model on `a`.
    fn open(&self, a: Accelerator) -> Result<Box<dyn Runner>, String>;
}

/// What became of one accelerator the plan tried.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Opened and verified: this one runs the model. Holds the verification
    /// detail (for example the canary agreement).
    Chosen(String),
    /// This build has no code or no runtime support for it.
    NotCompiled,
    /// The machine has no such hardware (skipped without opening).
    NoHardware,
    /// Opening failed or panicked.
    OpenFailed(String),
    /// It opened but its vectors were wrong; it is refused.
    Refused(String),
    /// Not tried because an earlier accelerator was chosen.
    NotNeeded,
}

#[derive(Clone, Debug)]
pub struct Attempt {
    pub accelerator: Accelerator,
    pub outcome: Outcome,
    /// Time spent opening and verifying (zero when skipped).
    pub elapsed: Duration,
}

/// The record of a selection: what was asked, what was chosen, and why every
/// accelerator before it was not.
#[derive(Clone, Debug)]
pub struct Selection {
    pub request: DeviceRequest,
    /// `None` only in the record of a failed strict request.
    pub chosen: Option<Accelerator>,
    pub attempts: Vec<Attempt>,
}

impl Selection {
    /// True when the chosen accelerator is not the first the plan wanted.
    pub fn fell_back(&self) -> bool {
        self.attempts
            .first()
            .is_some_and(|a| Some(a.accelerator) != self.chosen)
    }

    /// One line per attempt, ending in the verdict.
    pub fn why(&self) -> String {
        let mut s = String::new();
        for a in &self.attempts {
            let line = match &a.outcome {
                Outcome::Chosen(d) => format!("{}: chosen ({d})", a.accelerator),
                Outcome::NotCompiled => format!("{}: not available in this build", a.accelerator),
                Outcome::NoHardware => format!("{}: no such hardware found", a.accelerator),
                Outcome::OpenFailed(e) => format!("{}: failed to open: {e}", a.accelerator),
                Outcome::Refused(e) => format!("{}: refused, wrong vectors: {e}", a.accelerator),
                Outcome::NotNeeded => continue,
            };
            s.push_str(&line);
            s.push('\n');
        }
        match self.chosen {
            Some(c) => s.push_str(&format!("request {}: running on {c}", self.request)),
            None => s.push_str(&format!("request {}: nothing could run", self.request)),
        }
        s
    }
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".into())
}

/// Choose and open an accelerator for `request`.
///
/// `verify` receives the opened runner and returns `Ok(detail)` when its
/// vectors are right and `Err(why)` when they are not.
///
/// The error value carries the full [`Selection`] (with `chosen == None`); it
/// happens only for a strict request, or on a platform where even the CPU
/// failed.
pub fn select(
    request: DeviceRequest,
    platform: Platform,
    backend: &dyn Backend,
    verify: &dyn Fn(&dyn Runner) -> Result<String, String>,
) -> Result<(Box<dyn Runner>, Selection), Selection> {
    let order = plan(request, platform);
    let strict = request.strict();
    let mut attempts: Vec<Attempt> = Vec::new();
    let mut found: Option<Box<dyn Runner>> = None;
    for &acc in &order {
        if found.is_some() {
            attempts.push(Attempt {
                accelerator: acc,
                outcome: Outcome::NotNeeded,
                elapsed: Duration::ZERO,
            });
            continue;
        }
        let skip = |outcome| Attempt {
            accelerator: acc,
            outcome,
            elapsed: Duration::ZERO,
        };
        if !backend.compiled(acc) {
            attempts.push(skip(Outcome::NotCompiled));
            continue;
        }
        // A named accelerator is tried even when the cheap look finds no
        // hardware: the look can be wrong (containers, remote adapters).
        // The CPU is always tried.
        if !strict && acc != Accelerator::Cpu && backend.presence(acc) == Presence::Absent {
            attempts.push(skip(Outcome::NoHardware));
            continue;
        }
        let t0 = Instant::now();
        let tried = catch_unwind(AssertUnwindSafe(|| {
            let runner = backend.open(acc).map_err(Outcome::OpenFailed)?;
            match verify(runner.as_ref()) {
                Ok(detail) => Ok((runner, detail)),
                Err(why) => Err(Outcome::Refused(why)),
            }
        }));
        let elapsed = t0.elapsed();
        match tried {
            Ok(Ok((runner, detail))) => {
                attempts.push(Attempt {
                    accelerator: acc,
                    outcome: Outcome::Chosen(detail),
                    elapsed,
                });
                found = Some(runner);
            }
            Ok(Err(outcome)) => attempts.push(Attempt {
                accelerator: acc,
                outcome,
                elapsed,
            }),
            Err(p) => attempts.push(Attempt {
                accelerator: acc,
                outcome: Outcome::OpenFailed(format!("panic: {}", panic_text(p))),
                elapsed,
            }),
        }
    }
    let chosen = attempts
        .iter()
        .find(|a| matches!(a.outcome, Outcome::Chosen(_)))
        .map(|a| a.accelerator);
    let selection = Selection {
        request,
        chosen,
        attempts,
    };
    match found {
        Some(r) => Ok((r, selection)),
        None => Err(selection),
    }
}

impl fmt::Display for Selection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.why())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Os;
    use std::collections::HashMap;

    const LINUX: Platform = Platform {
        os: Os::Linux,
        x86_64: true,
        aarch64: false,
    };

    /// A runner that returns a fixed vector.
    struct Fixed(f32);
    impl Runner for Fixed {
        fn run(&self, batch: &[&[i64]]) -> Result<Vec<Vec<f32>>, String> {
            Ok(batch.iter().map(|_| vec![self.0]).collect())
        }
    }

    #[derive(Clone)]
    enum Fake {
        Works(f32),
        Fails(&'static str),
        Panics,
    }

    struct FakeBackend {
        compiled: Vec<Accelerator>,
        present: HashMap<Accelerator, Presence>,
        behaviour: HashMap<Accelerator, Fake>,
        opened: std::cell::RefCell<Vec<Accelerator>>,
    }

    impl FakeBackend {
        fn new(items: &[(Accelerator, Presence, Fake)]) -> Self {
            FakeBackend {
                compiled: items.iter().map(|i| i.0).collect(),
                present: items.iter().map(|i| (i.0, i.1)).collect(),
                behaviour: items.iter().map(|i| (i.0, i.2.clone())).collect(),
                opened: Default::default(),
            }
        }
    }

    impl Backend for FakeBackend {
        fn compiled(&self, a: Accelerator) -> bool {
            self.compiled.contains(&a)
        }
        fn presence(&self, a: Accelerator) -> Presence {
            self.present.get(&a).copied().unwrap_or(Presence::Unknown)
        }
        fn open(&self, a: Accelerator) -> Result<Box<dyn Runner>, String> {
            self.opened.borrow_mut().push(a);
            match &self.behaviour[&a] {
                Fake::Works(v) => Ok(Box::new(Fixed(*v))),
                Fake::Fails(why) => Err(why.to_string()),
                Fake::Panics => panic!("driver exploded"),
            }
        }
    }

    /// Accepts vectors equal to 1.0 only.
    fn verify(r: &dyn Runner) -> Result<String, String> {
        let v = r.run(&[&[1, 2, 3]])?;
        if (v[0][0] - 1.0).abs() < 1e-6 {
            Ok("canary ok".into())
        } else {
            Err(format!("got {}", v[0][0]))
        }
    }

    use Accelerator::*;
    use Presence::*;

    #[test]
    fn auto_takes_the_best_that_works() {
        let b = FakeBackend::new(&[
            (Cuda, Present, Fake::Works(1.0)),
            (WebGpu, Present, Fake::Works(1.0)),
            (Cpu, Present, Fake::Works(1.0)),
        ]);
        let (_, s) = select(DeviceRequest::Auto, LINUX, &b, &verify).unwrap();
        assert_eq!(s.chosen, Some(Cuda));
        assert!(!s.fell_back());
        assert_eq!(
            *b.opened.borrow(),
            vec![Cuda],
            "nothing after the winner is opened"
        );
    }

    #[test]
    fn falls_back_step_by_step_to_the_cpu() {
        let b = FakeBackend::new(&[
            (Cuda, Present, Fake::Fails("libcudart.so.13 not found")),
            (WebGpu, Present, Fake::Panics),
            (OpenVinoNpu, Unknown, Fake::Works(0.5)), // wrong vectors
            (Cpu, Present, Fake::Works(1.0)),
        ]);
        let (_, s) = select(DeviceRequest::Auto, LINUX, &b, &verify).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert!(s.fell_back());
        let outcomes: Vec<_> = s.attempts.iter().map(|a| a.outcome.clone()).collect();
        assert!(matches!(&outcomes[0], Outcome::OpenFailed(e) if e.contains("libcudart")));
        assert!(matches!(&outcomes[1], Outcome::OpenFailed(e) if e.contains("driver exploded")));
        assert!(matches!(&outcomes[2], Outcome::Refused(e) if e.contains("0.5")));
        // OpenVinoGpu is not compiled in this fake.
        assert_eq!(outcomes[3], Outcome::NotCompiled);
        assert!(matches!(&outcomes[4], Outcome::Chosen(_)));
        let why = s.why();
        assert!(why.contains("cuda: failed to open"));
        assert!(why.contains("openvino-npu: refused"));
        assert!(why.ends_with("request auto: running on cpu"));
    }

    #[test]
    fn missing_hardware_is_skipped_without_opening() {
        let b = FakeBackend::new(&[
            (Cuda, Absent, Fake::Works(1.0)),
            (WebGpu, Absent, Fake::Works(1.0)),
            (Cpu, Present, Fake::Works(1.0)),
        ]);
        let (_, s) = select(DeviceRequest::Auto, LINUX, &b, &verify).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert_eq!(*b.opened.borrow(), vec![Cpu]);
        assert_eq!(s.attempts[0].outcome, Outcome::NoHardware);
    }

    #[test]
    fn an_absent_accelerator_never_fails_the_call() {
        // Nothing but the CPU is compiled in.
        let b = FakeBackend::new(&[(Cpu, Present, Fake::Works(1.0))]);
        for req in [DeviceRequest::Auto, DeviceRequest::Gpu, DeviceRequest::Npu] {
            let (_, s) = select(req, LINUX, &b, &verify).unwrap();
            assert_eq!(s.chosen, Some(Cpu), "{req}");
        }
    }

    #[test]
    fn gpu_request_tries_gpus_only_then_the_cpu() {
        let b = FakeBackend::new(&[
            (OpenVinoNpu, Present, Fake::Works(1.0)),
            (Cpu, Present, Fake::Works(1.0)),
        ]);
        let (_, s) = select(DeviceRequest::Gpu, LINUX, &b, &verify).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert!(!b.opened.borrow().contains(&OpenVinoNpu));
    }

    #[test]
    fn npu_request_finds_the_npu() {
        let b = FakeBackend::new(&[
            (WebGpu, Present, Fake::Works(1.0)),
            (OpenVinoNpu, Unknown, Fake::Works(1.0)),
            (Cpu, Present, Fake::Works(1.0)),
        ]);
        let (_, s) = select(DeviceRequest::Npu, LINUX, &b, &verify).unwrap();
        assert_eq!(s.chosen, Some(OpenVinoNpu));
    }

    #[test]
    fn forcing_a_device_uses_only_that_device() {
        let b = FakeBackend::new(&[
            (Cuda, Present, Fake::Works(1.0)),
            (WebGpu, Present, Fake::Works(1.0)),
            (Cpu, Present, Fake::Works(1.0)),
        ]);
        let (_, s) = select(DeviceRequest::Only(WebGpu), LINUX, &b, &verify).unwrap();
        assert_eq!(s.chosen, Some(WebGpu));
        assert_eq!(*b.opened.borrow(), vec![WebGpu]);
        assert_eq!(s.attempts.len(), 1);
    }

    #[test]
    fn a_forced_device_that_fails_is_an_error_not_a_fallback() {
        let b = FakeBackend::new(&[
            (WebGpu, Present, Fake::Fails("no adapter")),
            (Cpu, Present, Fake::Works(1.0)),
        ]);
        let s = select(DeviceRequest::Only(WebGpu), LINUX, &b, &verify)
            .err()
            .expect("strict request fails");
        assert_eq!(s.chosen, None);
        assert!(s.why().contains("no adapter"));
        assert!(!b.opened.borrow().contains(&Cpu));
    }

    #[test]
    fn a_forced_device_is_tried_even_when_the_look_finds_no_hardware() {
        let b = FakeBackend::new(&[(Cuda, Absent, Fake::Works(1.0))]);
        let (_, s) = select(DeviceRequest::Only(Cuda), LINUX, &b, &verify).unwrap();
        assert_eq!(s.chosen, Some(Cuda));
    }

    #[test]
    fn a_forced_device_not_in_the_build_says_so() {
        let b = FakeBackend::new(&[(Cpu, Present, Fake::Works(1.0))]);
        let s = select(DeviceRequest::Only(Cuda), LINUX, &b, &verify)
            .err()
            .unwrap();
        assert_eq!(s.attempts[0].outcome, Outcome::NotCompiled);
        assert!(s.why().contains("not available in this build"));
    }

    #[test]
    fn forcing_the_cpu_never_touches_an_accelerator() {
        let b = FakeBackend::new(&[
            (Cuda, Present, Fake::Panics),
            (Cpu, Present, Fake::Works(1.0)),
        ]);
        let (_, s) = select(DeviceRequest::Only(Cpu), LINUX, &b, &verify).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert_eq!(*b.opened.borrow(), vec![Cpu]);
    }

    #[test]
    fn refused_vectors_are_never_used() {
        // A GPU that returns garbage must lose to a slower correct CPU.
        let b = FakeBackend::new(&[
            (WebGpu, Present, Fake::Works(0.0)),
            (Cpu, Present, Fake::Works(1.0)),
        ]);
        let (r, s) = select(DeviceRequest::Auto, LINUX, &b, &verify).unwrap();
        assert_eq!(s.chosen, Some(Cpu));
        assert_eq!(r.run(&[&[1]]).unwrap()[0][0], 1.0);
    }
}
