// SPDX-License-Identifier: BSD-3-Clause
//! Dual logistic descent from `solve_l2r_lr_dual`.

#![expect(
    clippy::many_single_char_names,
    reason = "The C solver uses these short names"
)]

use crate::{
    Error, Feature, Parameter,
    l2r_l2_svc::{at, same_len, shuffle_prefix, sparse_axpy, sparse_dot},
    messages::{Fixed, progress, wanted},
};

/// What one step reads and writes for a row. The values move with the row in
/// each shuffle, as in `dual_l1l2_svc`.
struct State<'a> {
    row: &'a [Feature],
    y: f64,
    /// The squared norm of the row.
    xtx: f64,
    /// The pair of dual values. Their sum is the cost of the row.
    alpha: [f64; 2],
    /// The row number before the shuffles.
    number: usize,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Keep the source loop in one place"
)]
#[expect(clippy::assign_op_pattern, reason = "Keep the C operand order")]
pub(crate) fn solve(
    rows: &[&[Feature]],
    y: &[f64],
    parameter: &Parameter,
    w: &mut [f64],
    cp: f64,
    cn: f64,
    row_costs: Option<&[f64]>,
    random: &mut dyn FnMut() -> u32,
    logarithm: fn(f64) -> f64,
) -> Result<usize, Error> {
    let l = rows.len();
    same_len(y.len(), l)?;
    let row_cost = |i: usize, yi: f64| match row_costs {
        Some(costs) => at(costs, i).copied(),
        None => Ok(if yi > 0.0 { cp } else { cn }),
    };
    let mut innereps = 1.0e-2;
    let innereps_min = if 1.0e-8 < parameter.eps {
        1.0e-8
    } else {
        parameter.eps
    };
    w.fill(0.0);
    let mut states = Vec::with_capacity(l);
    for (number, (row, &y)) in rows.iter().zip(y).enumerate() {
        let bound = row_cost(number, y)?;
        let initial = 0.001 * bound;
        let first = if initial < 1.0e-8 { initial } else { 1.0e-8 };
        let mut xtx = 0.0;
        for feature in *row {
            xtx += feature.value * feature.value;
        }
        sparse_axpy(y * first, row, w);
        states.push(State {
            row,
            y,
            xtx,
            alpha: [first, bound - first],
            number,
        });
    }
    let mut iter = 0usize;
    while iter < 300 {
        shuffle_prefix(&mut states, l, random)?;
        let mut newton_iter = 0usize;
        let mut gmax = 0.0;
        for state in &mut states {
            let (yi, a) = (state.y, state.xtx);
            let bound = row_cost(state.number, yi)?;
            let b = yi * sparse_dot(w, state.row);
            let [first, second] = state.alpha;
            let swapped = 0.5 * a * (second - first) + b < 0.0;
            let (alpha_old, sign) = if swapped {
                (second, -1.0)
            } else {
                (first, 1.0)
            };
            let mut z = alpha_old;
            if bound - z < 0.5 * bound {
                z = 0.1 * z;
            }
            let mut gp = a * (z - alpha_old) + sign * b + logarithm(z / (bound - z));
            gmax = if gmax > gp.abs() { gmax } else { gp.abs() };
            let mut inner_iter = 0usize;
            while inner_iter <= 100 {
                if gp.abs() < innereps {
                    break;
                }
                let gpp = a + bound / (bound - z) / z;
                let tmpz = z - gp / gpp;
                if tmpz <= 0.0 {
                    z *= 0.1;
                } else {
                    z = tmpz;
                }
                gp = a * (z - alpha_old) + sign * b + logarithm(z / (bound - z));
                newton_iter = newton_iter.checked_add(1).ok_or_else(Error::overflow)?;
                inner_iter = inner_iter.checked_add(1).ok_or_else(Error::overflow)?;
            }
            if inner_iter > 0 {
                state.alpha = if swapped {
                    [bound - z, z]
                } else {
                    [z, bound - z]
                };
                sparse_axpy(sign * (z - alpha_old) * yi, state.row, w);
            }
        }
        iter = iter.checked_add(1).ok_or_else(Error::overflow)?;
        if iter % 10 == 0 {
            progress(format_args!("."));
        }
        if gmax < parameter.eps {
            break;
        }
        let tenth = l.checked_div(10).ok_or_else(Error::overflow)?;
        if newton_iter <= tenth {
            let next = 0.1 * innereps;
            innereps = if innereps_min > next {
                innereps_min
            } else {
                next
            };
        }
    }
    if wanted() {
        // The sum depends on the order of the rows.
        states.sort_unstable_by_key(|state| state.number);
        let mut value = 0.0;
        for weight in &*w {
            value += weight * weight;
        }
        value *= 0.5;
        for state in &states {
            let bound = row_cost(state.number, state.y)?;
            let [first, second] = state.alpha;
            value +=
                first * logarithm(first) + second * logarithm(second) - bound * logarithm(bound);
        }
        progress(format_args!("\noptimization finished, #iter = {iter}\n"));
        progress(format_args!("Objective value = {}\n", Fixed(value, 6)));
    }
    Ok(iter)
}
