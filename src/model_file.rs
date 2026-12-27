// SPDX-License-Identifier: BSD-3-Clause
//! Model files in the LIBLINEAR text format.
//!
//! A file written here has the same bytes as the C `save_model` output for
//! the same model. Each program can read the files of the other one.

use std::{
    fmt::Write as _,
    fs::{self, File},
    io::{self, BufWriter, Write as _},
    path::Path,
    slice::Chunks,
    str::{FromStr, SplitAsciiWhitespace},
};

use crate::{Error, Model, Parameter, SolverType, format::general};

impl Model {
    /// Write the model to a file that C LIBLINEAR can load.
    ///
    /// The file holds the solver, the labels, the bias, rho and the weights.
    /// It does not hold the training options or the training scores.
    ///
    /// An existing file is written in place, as in C. It keeps its owner, its
    /// permissions and its links. If a write fails, the file is incomplete. To
    /// keep the old model in that case, save to a new name and rename the file.
    /// The new file then has its own owner and permissions, so set them first.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be written.
    /// Returns an error if the weights or labels do not fit the model size.
    ///
    /// ```
    /// use liblinear::{Model, Parameter, SolverType, parse_libsvm, train};
    /// let data = parse_libsvm("+1 1:1\n-1 1:-1\n", -1.0)?;
    /// let model = train(&data, &Parameter::new(SolverType::L2rLr))?;
    /// let path = std::env::temp_dir().join("liblinear_doc_model.txt");
    /// model.save(&path)?;
    /// assert_eq!(Model::load(&path)?.weights, model.weights);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        // All checks come before the file opens, so a bad model leaves the file.
        self.check_shape()?;
        let rows = self.weight_rows()?;
        write_file(path.as_ref(), &self.header(), rows).map_err(|source| Error::File {
            action: "write the model file",
            source,
        })
    }

    /// Return the text that [`Model::save`] writes.
    ///
    /// The text can need more memory than the weights. [`Model::save`] does not
    /// hold the full text in memory.
    ///
    /// # Errors
    ///
    /// Returns an error if the weights or labels do not fit the model size.
    ///
    /// ```
    /// use liblinear::{Parameter, SolverType, parse_libsvm, train};
    /// let data = parse_libsvm("+1 1:1\n-1 1:-1\n", -1.0)?;
    /// let model = train(&data, &Parameter::new(SolverType::L2rLr))?;
    /// assert!(model.to_text()?.starts_with("solver_type L2R_LR\nnr_class 2\n"));
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub fn to_text(&self) -> Result<String, Error> {
        self.check_shape()?;
        let mut text = self.header();
        for row in self.weight_rows()? {
            push_row(&mut text, row);
        }
        Ok(text)
    }

    /// Read a model file from this crate or from C LIBLINEAR.
    ///
    /// The file does not hold the training options.
    /// The parameter field gets the C defaults for the solver.
    /// The training scores and predictions are empty.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or is not a complete model.
    ///
    /// ```
    /// let error = liblinear::Model::load("no/such/file").unwrap_err();
    /// assert!(error.to_string().starts_with("Cannot read the model file."));
    /// ```
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let text = fs::read_to_string(path).map_err(|source| Error::File {
            action: "read the model file",
            source,
        })?;
        Self::from_text(&text)
    }

    /// Read a model from text. See [`Model::load`] for the rules.
    ///
    /// # Errors
    ///
    /// Returns an error if the text is not a complete model.
    ///
    /// ```
    /// let text = "solver_type L2R_LR\nnr_class 2\nlabel 1 -1\nnr_feature 1\nbias -1\nw\n0.5 \n";
    /// let model = liblinear::Model::from_text(text)?;
    /// assert_eq!(model.weights, [0.5]);
    /// assert_eq!(model.to_text()?, text);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub fn from_text(text: &str) -> Result<Self, Error> {
        let mut words = text.split_ascii_whitespace();
        let mut solver = None;
        let mut nr_class: Option<usize> = None;
        let mut nr_feature: Option<usize> = None;
        let mut bias: Option<f64> = None;
        let mut rho: Option<f64> = None;
        let mut labels = None;
        loop {
            match words.next() {
                Some("w") => break,
                Some("solver_type") => {
                    let name = words.next().unwrap_or("");
                    let value = SolverType::from_name(name).ok_or_else(|| {
                        Error::input(0, "Use a solver_type name of LIBLINEAR in the model file.")
                    })?;
                    set(&mut solver, value)?;
                }
                Some("nr_class") => set(&mut nr_class, value(&mut words)?)?,
                Some("nr_feature") => set(&mut nr_feature, value(&mut words)?)?,
                Some("bias") => set(&mut bias, value(&mut words)?)?,
                Some("rho") => set(&mut rho, value(&mut words)?)?,
                Some("label") => {
                    let count = nr_class.ok_or_else(|| {
                        Error::input(0, "Put nr_class before label in the model file.")
                    })?;
                    let list = (0..count)
                        .map(|_| value(&mut words))
                        .collect::<Result<Vec<i32>, _>>()?;
                    set(&mut labels, list)?;
                }
                Some(_) => {
                    return Err(Error::input(
                        0,
                        "Remove the unknown key from the model file header.",
                    ));
                }
                None => return Err(incomplete()),
            }
        }
        let solver = solver.ok_or_else(incomplete)?;
        let mut weights = Vec::new();
        for word in words {
            weights.push(parse(word)?);
        }
        let model = Self {
            parameter: Parameter::new(solver),
            nr_class: nr_class.ok_or_else(incomplete)?,
            nr_feature: nr_feature.ok_or_else(incomplete)?,
            bias: bias.ok_or_else(incomplete)?,
            rho,
            labels,
            weights,
            decision_values: Vec::new(),
            predictions: Vec::new(),
        };
        model.check_shape()?;
        Ok(model)
    }

    fn header(&self) -> String {
        let mut text = format!(
            "solver_type {}\nnr_class {}\n",
            self.parameter.solver_type.name(),
            self.nr_class
        );
        if let Some(labels) = &self.labels {
            text.push_str("label");
            for label in labels {
                // A write to a string does not fail.
                let _ = write!(text, " {label}");
            }
            text.push('\n');
        }
        let _ = write!(
            text,
            "nr_feature {}\nbias {}\n",
            self.nr_feature,
            general(self.bias, 17)
        );
        if let Some(rho) = self.rho {
            let _ = writeln!(text, "rho {}", general(rho, 17));
        }
        text.push_str("w\n");
        text
    }

    fn weight_rows(&self) -> Result<Chunks<'_, f64>, Error> {
        let columns = self.columns();
        if columns == 0 {
            return Err(size_error());
        }
        Ok(self.weights.chunks(columns))
    }

    // Check the fields that the solver needs, so that a scorer finds them.
    fn check_shape(&self) -> Result<(), Error> {
        let solver = self.parameter.solver_type;
        if self.bias.is_nan() {
            return Err(Error::input(0, "Set the model bias to a number."));
        }
        let width = self
            .nr_feature
            .checked_add(usize::from(self.bias >= 0.0))
            .and_then(|n| n.checked_mul(self.columns()))
            .ok_or_else(Error::overflow)?;
        if self.nr_class == 0 || self.weights.len() != width {
            return Err(size_error());
        }
        if solver == SolverType::OneclassSvm {
            if self.rho.is_none() {
                return Err(Error::MissingRho);
            }
        } else if self.rho.is_some() {
            return Err(Error::input(0, "Keep rho for solver 21 only."));
        }
        if solver.is_regression() || solver == SolverType::OneclassSvm {
            if self.labels.is_some() || self.nr_class != 2 {
                return Err(Error::input(
                    0,
                    "Use nr_class 2 and no label for a regression or one-class model.",
                ));
            }
            return Ok(());
        }
        match &self.labels {
            None => Err(Error::MissingLabels),
            Some(labels) if labels.len() != self.nr_class => {
                Err(Error::input(0, "Set one label for each class."))
            }
            Some(_) => Ok(()),
        }
    }
}

// The text of a large model needs more memory than its weights. Do not collect it here.
fn write_file(path: &Path, header: &str, rows: Chunks<'_, f64>) -> io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    file.write_all(header.as_bytes())?;
    for row in rows {
        for &weight in row {
            file.write_all(general(weight, 17).as_bytes())?;
            file.write_all(b" ")?;
        }
        file.write_all(b"\n")?;
    }
    // A drop hides the error of the last write.
    file.flush()
}

fn push_row(text: &mut String, row: &[f64]) {
    for &weight in row {
        text.push_str(&general(weight, 17));
        text.push(' ');
    }
    text.push('\n');
}

fn set<T>(slot: &mut Option<T>, value: T) -> Result<(), Error> {
    if slot.replace(value).is_some() {
        return Err(Error::input(
            0,
            "Remove the repeated key from the model file header.",
        ));
    }
    Ok(())
}

fn value<T: FromStr>(words: &mut SplitAsciiWhitespace<'_>) -> Result<T, Error> {
    parse(words.next().ok_or_else(incomplete)?)
}

fn parse<T: FromStr>(word: &str) -> Result<T, Error> {
    word.parse()
        .map_err(|_| Error::input(0, "Replace the model file value with a valid number."))
}

fn incomplete() -> Error {
    Error::input(
        0,
        "The model file is not complete. Save the model again and load the new file.",
    )
}

fn size_error() -> Error {
    Error::input(
        0,
        "The weight count does not fit the class and feature counts. Save the model again.",
    )
}
