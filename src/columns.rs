// SPDX-License-Identifier: BSD-3-Clause
//! Training rows sorted by feature, from `transpose` in `linear.cpp`.

use std::ops::Range;

use crate::{Error, Feature};

/// All columns in one block, as in C. Entries keep the row order.
pub(crate) struct Columns {
    /// Where each column starts, and the entry count at the end.
    starts: Vec<usize>,
    rows: Vec<u32>,
    values: Vec<f64>,
}

impl Columns {
    /// Sort the entries of checked rows into `n` columns.
    ///
    /// # Errors
    /// Returns an error when the row count does not fit in 32 bits.
    pub(crate) fn new(rows: &[&[Feature]], n: usize) -> Result<Self, Error> {
        let length = n.checked_add(1).ok_or_else(Error::overflow)?;
        let mut starts = vec![0usize; length];
        #[expect(
            clippy::indexing_slicing,
            reason = "Problem checked that each feature index is in 1 through n"
        )]
        for feature in rows.iter().copied().flatten() {
            starts[feature.index] = starts[feature.index].wrapping_add(1);
        }
        let mut count = 0usize;
        for start in &mut starts {
            count = count.wrapping_add(*start);
            *start = count;
        }
        let mut next = starts.clone();
        let mut columns = Self {
            starts,
            rows: vec![0; count],
            values: vec![0.0; count],
        };
        for (i, row) in rows.iter().enumerate() {
            let i = u32::try_from(i).map_err(|_| Error::Count { count: rows.len() })?;
            for feature in *row {
                #[expect(
                    clippy::indexing_slicing,
                    reason = "the first loop counted this entry in the same column"
                )]
                {
                    let slot = &mut next[feature.index.wrapping_sub(1)];
                    columns.rows[*slot] = i;
                    columns.values[*slot] = feature.value;
                    *slot = slot.wrapping_add(1);
                }
            }
        }
        Ok(columns)
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "the callers use a column below the column count"
    )]
    fn range(&self, column: usize) -> Range<usize> {
        self.starts[column]..self.starts[column.wrapping_add(1)]
    }

    /// Return the row number and the value of each entry in one column.
    #[expect(
        clippy::indexing_slicing,
        reason = "new sets each start to at most the entry count"
    )]
    pub(crate) fn column(&self, column: usize) -> impl Iterator<Item = (usize, f64)> {
        let range = self.range(column);
        let values = &self.values[range.clone()];
        self.rows[range]
            .iter()
            .zip(values)
            .map(|(&row, &value)| (row as usize, value))
    }

    /// Multiply each entry by the value of its row.
    pub(crate) fn scale_rows(&mut self, scale: &[f64]) {
        for (&row, value) in self.rows.iter().zip(&mut self.values) {
            #[expect(clippy::indexing_slicing, reason = "scale has one value for each row")]
            {
                *value *= scale[row as usize];
            }
        }
    }
}
