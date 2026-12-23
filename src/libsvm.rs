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
    io::{BufRead, BufReader},
    path::Path,
};

use crate::{
    Error, Feature, Model, Problem,
    problem::{finite, next_line, number},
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
/// Returns an error if the file cannot be read or has no feature.
/// Returns an error with the line number for an empty line, a label or a value
/// that is not a finite number, or an index that does not increase from 1.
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
    let (labels, rows) = read(open(path.as_ref())?)?;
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
    let (labels, rows) = read(text.as_bytes())?;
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
        let (labels, rows) = read(open(path.as_ref())?)?;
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
        let (labels, rows) = read(text.as_bytes())?;
        self.fit_rows(labels, rows)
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

type Rows = (Vec<f64>, Vec<Vec<Feature>>);

fn read(mut input: impl BufRead) -> Result<Rows, Error> {
    let mut labels = Vec::new();
    let mut rows = Vec::new();
    let mut text = String::new();
    while input.read_line(&mut text).map_err(unreadable)? != 0 {
        let (label, row) = read_line(&text, next_line(labels.len())?)?;
        labels.push(label);
        rows.push(row);
        text.clear();
    }
    if rows.is_empty() {
        return Err(Error::input(0, "Add at least one data row."));
    }
    Ok((labels, rows))
}

fn read_line(text: &str, line: usize) -> Result<(f64, Vec<Feature>), Error> {
    let mut fields = text.split_ascii_whitespace();
    let Some(label) = fields.next() else {
        return Err(Error::input(line, "Remove the empty line."));
    };
    let label = finite(label, line)
        .map_err(|_| Error::input(line, "Set the row label to a finite number."))?;
    let mut row = Vec::new();
    let mut previous = 0;
    for field in fields {
        let Some((index, value)) = field.split_once(':') else {
            return Err(Error::input(line, "Write each feature as index:value."));
        };
        let index: usize = number(index, line)?;
        // One index stays free for the bias.
        if index <= previous || index >= i32::MAX as usize {
            return Err(Error::input(
                line,
                "Use feature indices from 1 to 2147483646 in increasing order.",
            ));
        }
        previous = index;
        row.push(Feature {
            index,
            value: finite(value, line)?,
        });
    }
    row.shrink_to_fit();
    Ok((label, row))
}
