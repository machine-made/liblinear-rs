// SPDX-License-Identifier: BSD-3-Clause
//! Model files in the LIBLINEAR text format.
//!
//! A file written here has the same bytes as the C `save_model` output for
//! the same model. Each program can read the files of the other one.

use std::{
    fmt::Write as _,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, ErrorKind, Write},
    path::{Path, PathBuf},
    str::{FromStr, SplitAsciiWhitespace},
    sync::atomic::{AtomicUsize, Ordering},
};

use crate::{Error, Model, Parameter, SolverType, format::general};

impl Model {
    /// Write the model to a file that C LIBLINEAR can load.
    ///
    /// The file holds the solver, the labels, the bias, rho and the weights.
    /// It does not hold the training options or the training scores.
    ///
    /// The model goes to a new file in the same folder, which then takes the
    /// name. A failed write leaves an existing model as it was. The new file
    /// keeps the permissions of the old one. In these cases the model is
    /// written in place, as in C, and a failed write leaves an incomplete file:
    ///
    /// - The path is a symbolic link, a device or a pipe, such as `/dev/stdout`.
    ///   The link stays, and the file it points to gets the model.
    /// - The file has other names (hard links). All names show the new model.
    ///   This needs Unix. On other systems the other names keep the old model.
    /// - The system refuses the new file, its permissions or its new name, for
    ///   example in a folder without write permission or at a mount point.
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
        self.check_shape()?;
        let failed = |source| Error::File {
            action: "write the model file",
            source,
        };
        let write = |file: &File| {
            let mut output = BufWriter::new(file);
            self.write_text(&mut output)?;
            output.flush()
        };
        replace_file(path.as_ref(), write, rename).map_err(failed)
    }

    /// Return the text that [`Model::save`] writes.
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

    fn write_text(&self, output: &mut impl Write) -> std::io::Result<()> {
        output.write_all(self.header().as_bytes())?;
        let mut line = String::new();
        for row in self.weight_rows().map_err(std::io::Error::other)? {
            line.clear();
            push_row(&mut line, row);
            output.write_all(line.as_bytes())?;
        }
        Ok(())
    }

    fn weight_rows(&self) -> Result<std::slice::Chunks<'_, f64>, Error> {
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

/// Write a file so that its name never shows an incomplete one.
///
/// `rename` is the function below, or another one in a test.
fn replace_file(
    path: &Path,
    write: impl Fn(&File) -> io::Result<()>,
    rename: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    let in_place = || write(&File::create(path)?);
    // This call does not follow a symbolic link, so such a link is not a file here.
    let permissions = match fs::symlink_metadata(path) {
        Ok(old) if old.is_file() && !has_other_names(&old) => {
            // A file that refuses writing must also refuse a replacement.
            OpenOptions::new().write(true).open(path)?;
            Some(old.permissions())
        }
        Err(error) if error.kind() == ErrorKind::NotFound => None,
        _ => return in_place(),
    };
    let (file, temporary) = match temporary_file(path) {
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem
            ) =>
        {
            return in_place();
        }
        result => result?,
    };
    let written = write(&file).and_then(|()| file.sync_all());
    let ready = permissions.is_none_or(|old| file.set_permissions(old).is_ok());
    drop(file);
    let renamed = written.map(|()| ready && rename(&temporary, path).is_ok());
    if !matches!(renamed, Ok(true)) {
        // The error of the write is the one to report.
        let _ = fs::remove_file(&temporary);
    }
    // For example, the system refuses a new file at a mount point.
    if renamed? { Ok(()) } else { in_place() }
}

fn rename(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to)
}

/// Tell if the file has more than one name (hard links).
#[cfg(unix)]
fn has_other_names(file: &fs::Metadata) -> bool {
    std::os::unix::fs::MetadataExt::nlink(file) > 1
}

/// The standard library gives no link count for this system.
#[cfg(not(unix))]
fn has_other_names(_: &fs::Metadata) -> bool {
    false
}

fn temporary_file(path: &Path) -> io::Result<(File, PathBuf)> {
    // No process number: some systems have none. A name in use is skipped.
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    loop {
        let number = COUNT.fetch_add(1, Ordering::Relaxed);
        let temporary = path.with_file_name(format!(".liblinear-{number}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            result => return result.map(|file| (file, temporary)),
        }
    }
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

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "The tests use their own folder")]

    use super::{rename, replace_file, temporary_file};
    #[cfg(unix)]
    use std::{cell::Cell, path::Path};
    use std::{
        fs::{self, File},
        io::{Error, ErrorKind, Write},
        path::PathBuf,
        process,
    };

    fn folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("liblinear-{}-{name}", process::id()));
        fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn a_failed_write_keeps_the_old_file() {
        let folder = folder("failed");
        let path = folder.join("model");
        for old in [None, Some("old")] {
            if let Some(old) = old {
                fs::write(&path, old).unwrap();
            }
            let write = |mut file: &File| {
                file.write_all(b"half")?;
                Err(Error::other("full"))
            };
            let result = replace_file(&path, write, rename);
            assert_eq!(result.unwrap_err().to_string(), "full");
            assert_eq!(fs::read_to_string(&path).ok().as_deref(), old);
            assert_eq!(fs::read_dir(&folder).unwrap().count(), old.iter().count());
        }
        replace_file(&path, |mut file| file.write_all(b"new"), rename).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "new");
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_refused_new_name_is_written_in_place() {
        let folder = folder("mount");
        let path = folder.join("model");
        let refuse = |_: &std::path::Path, _: &std::path::Path| Err(ErrorKind::ResourceBusy.into());
        for text in ["one", "two"] {
            replace_file(&path, |mut file| file.write_all(text.as_bytes()), refuse).unwrap();
            assert_eq!(fs::read_to_string(&path).unwrap(), text);
            assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn all_names_of_a_file_show_the_new_model() {
        let folder = folder("names");
        let (path, other) = (folder.join("model"), folder.join("other"));
        fs::write(&path, "old").unwrap();
        fs::hard_link(&path, &other).unwrap();
        replace_file(&path, |mut file| file.write_all(b"new"), rename).unwrap();
        assert_eq!(fs::read_to_string(&other).unwrap(), "new");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_missing_folder_is_an_error() {
        let path = folder("missing").join("none").join("model");
        let error = replace_file(&path, |_| Ok(()), rename).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotFound);
    }

    #[cfg(unix)]
    #[test]
    fn a_name_that_cannot_exist_starts_no_new_file() {
        let folder = folder("long-name");
        let path = folder.join("m".repeat(300));
        let started = Cell::new(false);
        let write = |_: &File| {
            started.set(true);
            Ok(())
        };
        let error = replace_file(&path, write, rename).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidFilename);
        assert!(!started.get());
        fs::remove_dir_all(folder).unwrap();
    }

    // A full disk is the usual case, but a test cannot make one. Here the
    // path of the model just fits the system limit, and the longer path of
    // the new file does not.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_new_file_that_fails_keeps_the_old_file() {
        const LIMIT: usize = 4095;
        let top = folder("long-path");
        let mut folder = top.clone();
        let length = |path: &Path| path.as_os_str().len();
        while let Some(left @ 1..) = LIMIT
            .checked_sub("//model".len())
            .and_then(|limit| limit.checked_sub(length(&folder)))
        {
            folder.push("d".repeat(left.min(200)));
        }
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join("model");
        fs::write(&path, "old").unwrap();
        let error = replace_file(&path, |mut file| file.write_all(b"new"), rename).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidFilename);
        assert_eq!(fs::read_to_string(&path).unwrap(), "old");
        fs::remove_dir_all(top).unwrap();
    }

    #[test]
    fn names_in_use_are_skipped() {
        let folder = folder("left");
        let path = folder.join("model");
        let (_, first) = temporary_file(&path).unwrap();
        let name = first.file_stem().unwrap().to_str().unwrap();
        let (start, number) = name.rsplit_once('-').unwrap();
        let number: usize = number.parse().unwrap();
        let left: Vec<_> = (1..50)
            .map(|step| folder.join(format!("{start}-{}.tmp", number.saturating_add(step))))
            .collect();
        for path in &left {
            fs::write(path, "left").unwrap();
        }
        let (_, next) = temporary_file(&path).unwrap();
        assert!(!left.contains(&next));
        fs::remove_dir_all(folder).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_that_refuses_new_files_is_written_in_place() {
        use std::os::unix::fs::PermissionsExt;
        let folder = folder("closed");
        let path = folder.join("model");
        fs::write(&path, "old").unwrap();
        // The root user can still make files here, and takes the usual way.
        fs::set_permissions(&folder, fs::Permissions::from_mode(0o555)).unwrap();
        replace_file(&path, |mut file| file.write_all(b"new"), rename).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "new");
        fs::set_permissions(&folder, fs::Permissions::from_mode(0o755)).unwrap();
        fs::remove_dir_all(folder).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn links_and_permissions_stay() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let folder = folder("links");
        let (path, link) = (folder.join("model"), folder.join("link"));
        fs::write(&path, "old").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
        symlink(&path, &link).unwrap();
        for (target, text) in [(&path, "one"), (&link, "two")] {
            replace_file(target, |mut file| file.write_all(text.as_bytes()), rename).unwrap();
            assert_eq!(fs::read_to_string(&path).unwrap(), text);
            let mode = fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o640);
            assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        }
        fs::remove_dir_all(folder).unwrap();
    }
}
