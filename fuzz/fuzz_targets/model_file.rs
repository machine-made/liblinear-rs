// SPDX-License-Identifier: BSD-3-Clause
#![no_main]

use libfuzzer_sys::fuzz_target;
use liblinear::{Feature, Model};

// A file that loads must save to a text that loads to the same text again.
fuzz_target!(|text: &str| {
    let Ok(model) = Model::from_text(text) else {
        return;
    };
    let saved = model.to_text().expect("a loaded model has a valid shape");
    let again = Model::from_text(&saved).expect("a saved model loads");
    assert_eq!(again.to_text().expect("the shape is valid"), saved);
    liblinear_fuzz::score(&model, vec![vec![Feature { index: 1, value: 1.0 }]]);
});
