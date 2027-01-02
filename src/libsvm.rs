// SPDX-License-Identifier: BSD-3-Clause
//! Reader for the LIBSVM text format, the usual data format of LIBLINEAR.
//!
//! Each line holds a label, then `index:value` pairs in increasing index order.
//!
//! ```
//! let problem = liblinear::parse_libsvm("+1 1:0.5 3:2\n-1 2:1\n", -1.0)?;
//! assert_eq!(problem.nr_feature, 3);
//! assert_eq!(problem.labels, [1.0, -1.0]);
//! # Ok::<(), liblinear::Error>(())
//! ```

use std::{
    fs::File,
    io::{BufRead, BufReader, Cursor, Seek, SeekFrom},
    path::Path,
};

use crate::{
    Error, Feature, Model, Problem,
    cnum::{is_space, strtod, strtol, to_int},
    problem::{finite, next_line},
};

/// Read a LIBSVM data file.
///
/// The feature count is the largest index in the file. As in C, a model has a
/// weight for each index up to it, so one large index makes a large model.
/// Set `bias` to a nonnegative number to add a bias feature to each row.
/// The returned problem holds the C default parameters for solver 1.
///
/// # Errors
///
/// Returns an error if the file cannot be read.
/// Returns an error with the line number for an empty line, a label or value
/// that C cannot read, or an index that does not increase from 1. As in C,
/// labels and values may be NaN or infinite.
///
/// ```
/// let path = std::env::temp_dir().join("liblinear_doc_libsvm.txt");
/// std::fs::write(&path, "+1 1:0.5\n-1 2:1\n")?;
/// let problem = liblinear::read_libsvm(&path, 1.0)?;
/// assert_eq!(problem.nr_feature, 2);
/// assert_eq!(problem.rows[0].last().map(|f| f.index), Some(3));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn read_libsvm(path: impl AsRef<Path>, bias: f64) -> Result<Problem, Error> {
    let (labels, rows) = read_train(open(path.as_ref())?, bias).complete()?;
    Problem::new(labels, rows, bias)
}

/// Read LIBSVM data from text. See [`read_libsvm`] for the rules.
///
/// # Errors
///
/// Returns the same data errors as [`read_libsvm`].
///
/// ```
/// let error = liblinear::parse_libsvm("1 2:1 1:1\n", -1.0).unwrap_err();
/// assert!(error.to_string().starts_with("Line 1:"));
/// ```
pub fn parse_libsvm(text: &str, bias: f64) -> Result<Problem, Error> {
    let (labels, rows) = read_train(Cursor::new(text.as_bytes()), bias).complete()?;
    Problem::new(labels, rows, bias)
}

impl Model {
    /// Read a LIBSVM data file to score with this model.
    ///
    /// The rows take the feature count and the bias of the model.
    /// A feature that the model does not know is left out, as in C `predict`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`read_libsvm`], except that rows without a
    /// known feature are valid.
    ///
    /// ```
    /// use liblinear::{Parameter, SolverType, parse_libsvm, train};
    /// let data = parse_libsvm("+1 1:1\n-1 1:-1\n", -1.0)?;
    /// let model = train(&data, &Parameter::new(SolverType::L2rLr))?;
    /// let path = std::env::temp_dir().join("liblinear_doc_score.txt");
    /// std::fs::write(&path, "+1 1:2 9:5\n")?;
    /// assert_eq!(model.predict(&model.read_libsvm(&path)?)?, [1.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn read_libsvm(&self, path: impl AsRef<Path>) -> Result<Problem, Error> {
        let (labels, rows) = read(open(path.as_ref())?).complete()?;
        self.fit_rows(labels, rows)
    }

    /// Read LIBSVM data from text to score with this model.
    ///
    /// # Errors
    ///
    /// Returns the same data errors as [`Model::read_libsvm`].
    ///
    /// ```
    /// use liblinear::{Parameter, SolverType, parse_libsvm, train};
    /// let data = parse_libsvm("+1 1:1\n-1 1:-1\n", -1.0)?;
    /// let model = train(&data, &Parameter::new(SolverType::L2rLr))?;
    /// assert_eq!(model.predict(&model.parse_libsvm("0 1:-3\n")?)?, [-1.0]);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub fn parse_libsvm(&self, text: &str) -> Result<Problem, Error> {
        let (labels, rows) = read(text.as_bytes()).complete()?;
        self.fit_rows(labels, rows)
    }

    /// Read the rows up to the first error, as C `predict` scores them.
    pub(crate) fn read_until_error(&self, file: File) -> Result<(Problem, Option<Error>), Error> {
        let Read { labels, rows, stop } = read(BufReader::new(file));
        Ok((self.fit_rows(labels, rows)?, stop))
    }

    fn fit_rows(&self, labels: Vec<f64>, mut rows: Vec<Vec<Feature>>) -> Result<Problem, Error> {
        for row in &mut rows {
            // Index f + 1 belongs to the bias, so a data feature there must go.
            row.retain(|feature| feature.index <= self.nr_feature);
        }
        Problem::with_width(labels, rows, self.nr_feature, self.bias)
    }
}

fn open(path: &Path) -> Result<BufReader<File>, Error> {
    File::open(path).map(BufReader::new).map_err(unreadable)
}

fn unreadable(source: std::io::Error) -> Error {
    Error::File {
        action: "read the data file",
        source,
    }
}

/// Read one row weight per line. Training checks the count and the sign.
pub(crate) fn read_row_weights(path: &Path) -> Result<Vec<f64>, Error> {
    let unreadable = |source| Error::File {
        action: "read the weight file",
        source,
    };
    let input = File::open(path).map(BufReader::new).map_err(unreadable)?;
    let mut weights = Vec::new();
    for text in input.lines() {
        let line = next_line(weights.len())?;
        weights.push(finite(text.map_err(unreadable)?.trim(), line)?);
    }
    Ok(weights)
}

/// The rows of a file and the error that ended the reading, if any.
pub(crate) struct Read {
    pub(crate) labels: Vec<f64>,
    pub(crate) rows: Vec<Vec<Feature>>,
    pub(crate) stop: Option<Error>,
}

impl Read {
    fn complete(self) -> Result<(Vec<f64>, Vec<Vec<Feature>>), Error> {
        self.stop.map_or(Ok((self.labels, self.rows)), Err)
    }
}

fn read(input: impl BufRead) -> Read {
    read_once(input, 1024).0
}

fn read_once(input: impl BufRead, max_len: usize) -> (Read, bool) {
    let mut read = Read {
        labels: Vec::new(),
        rows: Vec::new(),
        stop: None,
    };
    let mut lines = CLineReader::new(input, max_len);
    let mut read_all = || -> Result<(), Error> {
        while let Some(text) = lines.next().map_err(unreadable)? {
            let (label, row) = read_line(&text, next_line(read.labels.len())?)?;
            read.labels.push(label);
            read.rows.push(row);
        }
        Ok(())
    };
    let result = read_all();
    read.stop = result.err();
    (read, lines.seen_nul)
}

/// C's `fgets`/`strlen` loop keeps its buffer size across logical lines. A NUL
/// hides a newline, so the following piece overwrites the bytes after the NUL.
struct CLineReader<R> {
    input: R,
    pending: Vec<u8>,
    offset: usize,
    max_len: usize,
    seen_nul: bool,
    pending_has_nul: bool,
}

impl<R: BufRead> CLineReader<R> {
    fn new(input: R, max_len: usize) -> Self {
        Self {
            input,
            pending: Vec::new(),
            offset: 0,
            max_len,
            seen_nul: false,
            pending_has_nul: false,
        }
    }

    fn refill(&mut self) -> std::io::Result<bool> {
        if self.offset < self.pending.len() {
            return Ok(true);
        }
        self.pending.clear();
        self.offset = 0;
        if self.input.read_until(b'\n', &mut self.pending)? == 0 {
            return Ok(false);
        }
        self.pending_has_nul = self.pending.contains(&0);
        self.seen_nul |= self.pending_has_nul;
        Ok(true)
    }

    fn next(&mut self) -> std::io::Result<Option<Vec<u8>>> {
        if !self.refill()? {
            return Ok(None);
        }
        // The common path reads one physical line with no copy or byte loop.
        if self.offset == 0 && !self.pending_has_nul {
            let text = std::mem::take(&mut self.pending);
            let no_newline = text.last() != Some(&b'\n');
            while text.len() >= self.max_len {
                self.max_len = self.max_len.saturating_mul(2);
            }
            // C makes one more `fgets` attempt after an unterminated line.
            // Even at EOF, it doubles the buffer before that attempt.
            if no_newline {
                self.max_len = self.max_len.saturating_mul(2);
            }
            return Ok(Some(text));
        }
        let mut line = Vec::new();
        loop {
            if !self.refill()? {
                return Ok(Some(line));
            }
            let available = self.pending.len().saturating_sub(self.offset);
            let width = self.max_len.saturating_sub(line.len()).saturating_sub(1);
            let count = available.min(width);
            let end = self.offset.saturating_add(count);
            line.extend_from_slice(self.pending.get(self.offset..end).unwrap_or_default());
            self.offset = end;
            if let Some(nul) = line.iter().position(|&b| b == 0) {
                line.truncate(nul);
            }
            if line.last() == Some(&b'\n') {
                return Ok(Some(line));
            }
            self.max_len = self.max_len.saturating_mul(2);
        }
    }
}

fn read_train(mut input: impl BufRead + Seek, bias: f64) -> Read {
    let (normal, has_nul) = read_once(&mut input, 1024);
    if !has_nul {
        return normal;
    }
    if let Err(source) = input.seek(SeekFrom::Start(0)) {
        return Read {
            labels: Vec::new(),
            rows: Vec::new(),
            stop: Some(unreadable(source)),
        };
    }
    let mut first = CLineReader::new(&mut input, 1024);
    let mut rows = 0_usize;
    let mut elements = 0_usize;
    let first_pass = || -> Result<(), Error> {
        while let Some(text) = first.next().map_err(unreadable)? {
            rows = rows.checked_add(1).ok_or_else(Error::overflow)?;
            let mut words = text
                .split(|&b| matches!(b, b' ' | b'\t'))
                .filter(|word| !word.is_empty());
            words.next();
            for word in words {
                if word.first() == Some(&b'\n') {
                    break;
                }
                elements = elements.checked_add(1).ok_or_else(Error::overflow)?;
            }
            elements = elements.checked_add(1).ok_or_else(Error::overflow)?;
        }
        Ok(())
    }();
    if let Err(error) = first_pass {
        return Read {
            labels: Vec::new(),
            rows: Vec::new(),
            stop: Some(error),
        };
    }
    let capacity = first.max_len;
    let allocated = elements.saturating_add(rows);
    if let Err(source) = input.seek(SeekFrom::Start(0)) {
        return Read {
            labels: Vec::new(),
            rows: Vec::new(),
            stop: Some(unreadable(source)),
        };
    }
    let mut second = CLineReader::new(input, capacity);
    let mut read = Read {
        labels: Vec::new(),
        rows: Vec::new(),
        stop: None,
    };
    let mut used = 0_usize;
    let mut last_label = None;
    for _ in 0..rows {
        let parsed = (|| -> Result<(f64, Vec<Feature>), Error> {
            let (label, row) = match second.next().map_err(unreadable)? {
                Some(text) => read_line(&text, next_line(read.labels.len())?)?,
                // C ignores readline's NULL result. strtok has already cut the
                // previous buffer at its label, so the repeated row has no features.
                None => (last_label.ok_or_else(Error::overflow)?, Vec::new()),
            };
            last_label = Some(label);
            used = used
                .saturating_add(row.len())
                .saturating_add(1_usize.saturating_add(usize::from(bias >= 0.0)));
            if used > allocated {
                return Err(Error::overflow());
            }
            Ok((label, row))
        })();
        match parsed {
            Ok((label, row)) => {
                read.labels.push(label);
                read.rows.push(row);
            }
            Err(error) => {
                read.stop = Some(error);
                break;
            }
        }
    }
    read
}

/// C `strtok` on one line: the next word that ends at one of `ends`.
struct Words<'a> {
    text: &'a [u8],
}

impl<'a> Words<'a> {
    fn next(&mut self, ends: &[u8]) -> Option<&'a [u8]> {
        let is_end = |byte: &u8| ends.contains(byte);
        let start = self.text.iter().position(|byte| !is_end(byte))?;
        let text = self.text.get(start..)?;
        let length = text.iter().position(is_end).unwrap_or(text.len());
        let (word, rest) = text.split_at_checked(length)?;
        self.text = rest.get(1..).unwrap_or_default();
        Some(word)
    }
}

/// Read one line by the rules of C `train` and `predict`.
///
/// C takes the text up to the next colon as an index and the text after it, up
/// to a space or a tab, as a value. So it ignores words after the last pair.
fn read_line(text: &[u8], line: usize) -> Result<(f64, Vec<Feature>), Error> {
    let mut words = Words { text };
    let Some(word) = words.next(b" \t\n") else {
        return Err(Error::input(line, "Remove the empty line."));
    };
    let label = strtod(word);
    if label.length == 0 || label.length != word.len() {
        return Err(Error::input(line, "Set the row label to a number."));
    }
    let mut row = Vec::new();
    let mut previous = 0;
    while let (Some(index), Some(value)) = (words.next(b":"), words.next(b" \t")) {
        let found = strtol(index);
        if found.length == 0 || found.length != index.len() || found.out_of_range {
            return Err(Error::input(line, "Write each feature as index:value."));
        }
        // C keeps the low 32 bits of the index.
        let index = usize::try_from(to_int(found.value)).unwrap_or(0);
        if index <= previous {
            return Err(Error::input(
                line,
                "Use feature indices from 1 to 2147483647 in increasing order.",
            ));
        }
        previous = index;
        let found = strtod(value);
        if found.length == 0 || value.get(found.length).is_some_and(|&byte| !is_space(byte)) {
            return Err(Error::input(line, "Replace the value with a valid number."));
        }
        if found.out_of_range {
            return Err(Error::input(
                line,
                "The value is too large or too small for a number. Scale the feature.",
            ));
        }
        row.push(Feature {
            index,
            value: found.value,
        });
    }
    row.shrink_to_fit();
    Ok((label.value, row))
}

#[cfg(test)]
mod tests {
    use super::{CLineReader, read_line};

    #[test]
    #[expect(clippy::unwrap_used, reason = "The test reads its own lines")]
    fn a_line_has_the_rules_of_strtok() {
        let row = |text: &str| -> Vec<(usize, f64)> {
            let mut lines = CLineReader::new(text.as_bytes(), 1024);
            let line = lines.next().unwrap().unwrap();
            let (_, row) = read_line(&line, 1).unwrap();
            row.iter().map(|f| (f.index, f.value)).collect()
        };
        for same in [
            "1 1:0.5 3:2",
            "1 1:0.5 3:2 \n",
            "  1\t1:0x1p-1\t 3:2\r\n",
            "1 1:0.5 3:2 and more words\n",
            "1 1: 0.5 ::3:2 :\n",
            "1 1:0.5 4294967299:2\n",
            "1 +1:5e-1 03:2\rwords",
        ] {
            assert_eq!(row(same), [(1, 0.5), (3, 2.0)], "{same:?}");
        }
        assert_eq!(row("1 words"), []);
        assert_eq!(row("1 1:\0"), []);
        for wrong in [
            "",
            " \t\n",
            "a 1:1",
            "1\r\n",
            "1 1:\n",
            "1 1 :2",
            "1 x 1:2",
            "1 1:2:3",
            "1 1:2x",
            "1 2:1 2:1",
            "1 0:1",
            "1 1:1e999",
            "1 1:1e-310",
            "1 99999999999999999999:1",
        ] {
            assert!(read_line(wrong.as_bytes(), 1).is_err(), "{wrong:?}");
        }
    }
}
