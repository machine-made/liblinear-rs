// SPDX-License-Identifier: BSD-3-Clause
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|text: &str| {
    for bias in [-1.0, 1.0] {
        if let Ok(problem) = liblinear::parse_libsvm(text, bias) {
            assert_eq!(problem.labels.len(), problem.rows.len());
        }
    }
});
