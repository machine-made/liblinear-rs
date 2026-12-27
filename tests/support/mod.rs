// SPDX-License-Identifier: BSD-3-Clause
//! Read the C model files that `scripts/freeze_models.sh` saves.

use std::{collections::BTreeMap, fs, path::Path};

/// The model files in a folder of `reference`, by name. A line `== NAME` stands
/// before the bytes of each.
pub(crate) fn c_models(folder: &str) -> BTreeMap<String, String> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join(folder);
    let mut models = BTreeMap::new();
    for entry in fs::read_dir(folder).unwrap() {
        let mut name = String::new();
        let text = fs::read_to_string(entry.unwrap().path()).unwrap();
        for line in text.split_inclusive('\n') {
            if let Some(next) = line.strip_prefix("== ") {
                next.trim_end().clone_into(&mut name);
                let earlier = models.insert(name.clone(), String::new());
                assert!(earlier.is_none(), "{name}");
            } else {
                models.get_mut(&name).unwrap().push_str(line);
            }
        }
    }
    models
}
