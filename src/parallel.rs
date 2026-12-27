// SPDX-License-Identifier: BSD-3-Clause
//! Run independent jobs on scoped threads and return the results in job order.

use std::{
    num::NonZeroUsize,
    panic::resume_unwind,
    sync::atomic::{AtomicUsize, Ordering},
    thread::{Builder, scope},
};

use crate::Error;

/// Call `job` for 0 to `count` - 1 and return the results in that order.
///
/// The caller's thread works too. If the system starts no thread, as in
/// WebAssembly, the caller does all jobs. An error returns the one with the
/// lowest job number, so it does not depend on the thread count.
pub(crate) fn in_order<T: Send>(
    threads: NonZeroUsize,
    count: usize,
    job: impl Fn(usize) -> Result<T, Error> + Sync,
) -> Result<Vec<T>, Error> {
    let helpers = threads.get().min(count).saturating_sub(1);
    if helpers == 0 {
        return (0..count).map(job).collect();
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        loop {
            // Each thread stops after one number at or above `count`.
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                return done;
            }
            done.push((i, job(i)));
        }
    };
    let mut results = scope(|scope| {
        let handles: Vec<_> = (0..helpers)
            .map_while(|_| Builder::new().spawn_scoped(scope, work).ok())
            .collect();
        let mut results = work();
        for handle in handles {
            match handle.join() {
                Ok(done) => results.extend(done),
                Err(cause) => resume_unwind(cause),
            }
        }
        results
    });
    results.sort_unstable_by_key(|(i, _)| *i);
    results.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use super::in_order;
    use crate::Error;
    use std::num::NonZeroUsize;

    // Without a second thread, `in_order` runs the jobs one after the other. That
    // is right on WebAssembly, so the test does not apply there.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    #[expect(clippy::unwrap_used, reason = "The test uses fixed thread counts")]
    fn two_threads_work_at_the_same_time() {
        use std::{
            sync::{Condvar, Mutex},
            time::Duration,
        };
        // Each job waits for the other. One thread alone cannot do that.
        let started = Mutex::new(0);
        let both = Condvar::new();
        let met = in_order(NonZeroUsize::new(2).unwrap(), 2, |_| {
            let mut count = started.lock().unwrap();
            *count += 1;
            both.notify_all();
            let limit = Duration::from_secs(30);
            let (_count, wait) = both
                .wait_timeout_while(count, limit, |count| *count < 2)
                .unwrap();
            Ok(!wait.timed_out())
        });
        assert_eq!(met.unwrap(), [true, true]);
    }

    #[test]
    #[expect(clippy::unwrap_used, reason = "The test uses fixed thread counts")]
    fn keeps_the_order_and_the_first_error() {
        for threads in [1, 2, 7, 100] {
            let threads = NonZeroUsize::new(threads).unwrap();
            let squares = in_order(threads, 50, |i| Ok(i.pow(2))).unwrap();
            assert!(
                squares
                    .iter()
                    .enumerate()
                    .all(|(i, square)| i.pow(2) == *square)
            );
            assert_eq!(in_order(threads, 0, Ok).unwrap(), [] as [usize; 0]);
            let failed = in_order(threads, 50, |i| {
                if i < 20 {
                    Ok(i)
                } else {
                    Err(Error::index(i, 20))
                }
            });
            assert!(matches!(failed, Err(Error::Index { index: 20, .. })));
        }
    }
}
