use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Combined wall-clock and monotonic timestamp reading (in milliseconds).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockReading {
    pub wall_ms: u64,
    pub mono_ms: u64,
}

/// Clock source used by `Gate` for capsule expiry and wall-clock rollback detection.
pub trait Clock: Send + Sync {
    fn now(&self) -> ClockReading;
}

/// Production clock backed by `SystemTime` + `Instant`.
#[derive(Debug)]
pub struct SystemClock {
    mono_epoch: Instant,
}

impl SystemClock {
    pub fn new() -> Self {
        Self {
            mono_epoch: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> ClockReading {
        let wall_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0);
        let mono_ms = u64::try_from(self.mono_epoch.elapsed().as_millis()).unwrap_or(u64::MAX);
        ClockReading { wall_ms, mono_ms }
    }
}

/// Deterministic clock for tests (supports advancing and simulating wall-clock rollback).
#[derive(Debug, Clone)]
pub struct ManualClock {
    inner: Arc<Mutex<ClockReading>>,
}

impl ManualClock {
    pub fn new(wall_ms: u64, mono_ms: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(ClockReading { wall_ms, mono_ms })),
        }
    }

    pub fn set(&self, wall_ms: u64, mono_ms: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            *guard = ClockReading { wall_ms, mono_ms };
        }
    }

    pub fn set_wall_ms(&self, wall_ms: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.wall_ms = wall_ms;
        }
    }

    pub fn advance_ms(&self, delta_ms: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.wall_ms = guard.wall_ms.saturating_add(delta_ms);
            guard.mono_ms = guard.mono_ms.saturating_add(delta_ms);
        }
    }
}

impl Clock for ManualClock {
    fn now(&self) -> ClockReading {
        self.inner.lock().map(|g| *g).unwrap_or(ClockReading {
            wall_ms: 0,
            mono_ms: 0,
        })
    }
}

impl Clock for Arc<ManualClock> {
    fn now(&self) -> ClockReading {
        ManualClock::now(self)
    }
}
