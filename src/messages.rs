// SPDX-License-Identifier: BSD-3-Clause
//! Progress lines and warnings, which C LIBLINEAR prints while it trains.
//!
//! The library prints nothing by itself. [`set_message_handler`] names a
//! function that receives each text, as `set_print_string_function` does in C.

use std::{
    cell::{Cell, RefCell},
    fmt::{self, Write as _},
    sync::{PoisonError, RwLock},
};

use crate::{Error, parallel::in_order};

/// One text from the library, with the bytes that C LIBLINEAR writes.
///
/// ```
/// use liblinear::Message;
/// let text = |message: Message<'_>| match message {
///     Message::Progress(text) | Message::Warning(text) => text.to_owned(),
///     _ => String::new(),
/// };
/// assert_eq!(text(Message::Progress("rho = 1.000000\n")), "rho = 1.000000\n");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Message<'a> {
    /// Progress and results of a solver. C writes them to standard output.
    Progress(&'a str),
    /// A warning that C writes to standard error.
    Warning(&'a str),
}

/// A function that receives messages.
///
/// ```
/// let handler: liblinear::MessageHandler = |message| drop(message);
/// handler(liblinear::Message::Progress("."));
/// ```
pub type MessageHandler = fn(Message<'_>);

static HANDLER: RwLock<Option<MessageHandler>> = RwLock::new(None);

/// A message that waits until the jobs before it are done.
enum Held {
    Progress(String),
    Warning(String),
}

thread_local! {
    /// Messages of a job that runs next to others. They wait for their turn.
    static HELD: RefCell<Option<Vec<Held>>> = const { RefCell::new(None) };
    /// True while the parameter search trains. C prints no progress then.
    static QUIET: Cell<bool> = const { Cell::new(false) };
}

/// Set the function that receives all messages of this process.
///
/// `None`, the value at the start, drops the messages. The function gets one
/// call for each `printf` of C, so the texts in a row are the output of C.
/// Calls with more than one thread pass their messages on in the order of a
/// call with one thread. The handler serves the whole process, so messages of
/// two calls at the same time can mix.
///
/// ```
/// use liblinear::{Message, Parameter, SolverType, parse_libsvm, set_message_handler, train};
/// set_message_handler(Some(|message| match message {
///     Message::Progress(text) => print!("{text}"),
///     Message::Warning(text) => eprint!("{text}"),
///     _ => {}
/// }));
/// let data = parse_libsvm("+1 1:1\n-1 1:-1\n", -1.0)?;
/// train(&data, &Parameter::new(SolverType::L2rL2lossSvcDual))?;
/// set_message_handler(None);
/// # Ok::<(), liblinear::Error>(())
/// ```
pub fn set_message_handler(handler: Option<MessageHandler>) {
    *HANDLER.write().unwrap_or_else(PoisonError::into_inner) = handler;
}

fn handler() -> Option<MessageHandler> {
    // The lock ends here, so a handler can set another handler.
    *HANDLER.read().unwrap_or_else(PoisonError::into_inner)
}

/// Is a receiver there for progress? If not, a solver leaves out the sums that
/// only the output needs.
pub(crate) fn wanted() -> bool {
    !QUIET.get() && handler().is_some()
}

/// Send one progress text.
pub(crate) fn progress(text: fmt::Arguments<'_>) {
    if wanted() {
        let text = text.to_string();
        if !hold(|| Held::Progress(text.clone())) {
            pass_on(Message::Progress(&text));
        }
    }
}

/// Send one warning. The quiet search of C sends warnings too.
pub(crate) fn warning(text: fmt::Arguments<'_>) {
    if handler().is_some() {
        let text = text.to_string();
        if !hold(|| Held::Warning(text.clone())) {
            pass_on(Message::Warning(&text));
        }
    }
}

fn pass_on(message: Message<'_>) {
    if let Some(handler) = handler() {
        handler(message);
    }
}

/// Keep a message if this thread collects them.
fn hold(message: impl FnOnce() -> Held) -> bool {
    HELD.with_borrow_mut(|held| held.as_mut().map(|held| held.push(message())).is_some())
}

/// Run a training of the search without progress.
pub(crate) fn quietly<T>(work: impl FnOnce() -> T) -> T {
    let before = QUIET.replace(true);
    let result = work();
    QUIET.set(before);
    result
}

/// Do the jobs of [`in_order`] and pass their messages on in job order.
///
/// With one thread the messages go out at once.
pub(crate) fn jobs_in_order<T: Send>(
    threads: std::num::NonZeroUsize,
    count: usize,
    job: impl Fn(usize) -> Result<T, Error> + Sync,
) -> Result<Vec<T>, Error> {
    if threads.get().min(count) < 2 || handler().is_none() {
        return in_order(threads, count, job);
    }
    let quiet = QUIET.get();
    let results = in_order(threads, count, |i| {
        let outer = (QUIET.replace(quiet), HELD.replace(Some(Vec::new())));
        let result = job(i);
        QUIET.set(outer.0);
        Ok((HELD.replace(outer.1).unwrap_or_default(), result))
    })?;
    let mut values = Vec::with_capacity(count);
    for (messages, result) in results {
        for message in messages {
            match message {
                Held::Progress(text) => progress(format_args!("{text}")),
                Held::Warning(text) => warning(format_args!("{text}")),
            }
        }
        values.push(result?);
    }
    Ok(values)
}

/// A number as C `printf("%.{precision}f")` writes it.
pub(crate) struct Fixed(pub(crate) f64, pub(crate) usize);

impl fmt::Display for Fixed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_finite() {
            let text = format!("{:.*}", self.1, self.0);
            return pad(f, &text);
        }
        pad(f, &crate::format::general(self.0, 1))
    }
}

/// A number as C `printf("%.{precision}e")` writes it.
pub(crate) struct Scientific(pub(crate) f64, pub(crate) usize);

impl fmt::Display for Scientific {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.0.is_finite() {
            return pad(f, &crate::format::general(self.0, 1));
        }
        let text = format!("{:.*e}", self.1, self.0);
        let (digits, exponent) = text.split_once('e').unwrap_or((&text, "0"));
        let mut text = digits.to_owned();
        write!(text, "e{:+03}", exponent.parse::<i32>().unwrap_or(0))?;
        pad(f, &text)
    }
}

// C puts numbers at the right end of their width.
fn pad(f: &mut fmt::Formatter<'_>, text: &str) -> fmt::Result {
    let width = f.width().unwrap_or(0);
    write!(f, "{text:>width$}")
}

#[cfg(test)]
mod tests {
    use super::{Fixed, Scientific};

    #[test]
    fn numbers_look_like_those_of_printf() {
        assert_eq!(format!("{:7}", Fixed(-3.0, 2)), "  -3.00");
        assert_eq!(Fixed(1e22, 6).to_string(), "10000000000000000000000.000000");
        assert_eq!(Fixed(-0.0, 6).to_string(), "-0.000000");
        assert_eq!(format!("{:7}", Fixed(f64::NEG_INFINITY, 2)), "   -inf");
        assert_eq!(Scientific(1234.5, 3).to_string(), "1.234e+03");
        assert_eq!(Scientific(0.0, 2).to_string(), "0.00e+00");
        assert_eq!(Scientific(-9.9999e-101, 3).to_string(), "-1.000e-100");
        assert_eq!(format!("{:5}", Scientific(f64::INFINITY, 3)), "  inf");
    }
}
