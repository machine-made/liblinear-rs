// SPDX-License-Identifier: BSD-3-Clause
//! Dual coordinate descent from `solve_l2r_l1l2_svc`.

#![expect(
    clippy::many_single_char_names,
    reason = "The C solver uses these short names"
)]

use crate::{
    Error, Feature, Parameter, SolverType,
    l2r_l2_svc::{
        at, at_mut, load_early, same_len, shuffle_prefix, sparse_axpy, sparse_dot, swap_at,
    },
    messages::{Fixed, progress, wanted},
};

/// What one step reads and writes for a row. C keeps these values in separate
/// arrays and shuffles row numbers. Here the values move with the row, so that
/// the processor reads them in memory order.
struct State<'a> {
    row: &'a [Feature],
    y: f64,
    /// The diagonal entry of the quadratic term.
    qd: f64,
    alpha: f64,
    /// The row number before the shuffles.
    number: usize,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Keep the source loop in one place"
)]
pub(crate) fn solve(
    rows: &[&[Feature]],
    y: &[f64],
    parameter: &Parameter,
    w: &mut [f64],
    cp: f64,
    cn: f64,
    row_costs: Option<&[f64]>,
    random: &mut dyn FnMut() -> u32,
) -> Result<usize, Error> {
    let l = rows.len();
    same_len(y.len(), l)?;
    let limits = |cost: f64| {
        if parameter.solver_type == SolverType::L2rL1lossSvcDual {
            (0.0, cost)
        } else {
            (0.5 / cost, f64::INFINITY)
        }
    };
    let (negative, positive) = (limits(cn), limits(cp));
    // Return the diagonal term and the upper bound of one row.
    let row_limits = |i: usize, yi: f64| match row_costs {
        Some(costs) => at(costs, i).map(|&cost| limits(cost)),
        None => Ok(if yi > 0.0 { positive } else { negative }),
    };
    // Each alpha starts at 0. C still adds 0 * feature to w, which turns NaN or inf into NaN.
    w.fill(0.0);
    let mut states = Vec::with_capacity(l);
    for (number, (row, &y)) in rows.iter().zip(y).enumerate() {
        let mut norm = 0.0;
        for feature in *row {
            norm += feature.value * feature.value;
        }
        sparse_axpy(y * 0.0, row, w);
        let (diag, _) = row_limits(number, y)?;
        states.push(State {
            row,
            y,
            qd: diag + norm,
            alpha: 0.0,
            number,
        });
    }
    let mut active_size = l;
    let mut pgmax_old = f64::INFINITY;
    let mut pgmin_old = f64::NEG_INFINITY;
    let mut iter = 0usize;
    while iter < 300 {
        let mut pgmax_new = f64::NEG_INFINITY;
        let mut pgmin_new = f64::INFINITY;
        shuffle_prefix(&mut states, active_size, random)?;
        let mut s = 0;
        while s < active_size {
            if let [_, next, ..] = states.get(s..active_size).unwrap_or_default() {
                load_early(next.row);
            }
            let state = at_mut(&mut states, s)?;
            let (yi, alpha_i) = (state.y, state.alpha);
            let mut g = yi * sparse_dot(w, state.row) - 1.0;
            let (diag_yi, bound) = row_limits(state.number, yi)?;
            g += alpha_i * diag_yi;
            let mut pg = 0.0;
            #[expect(
                clippy::float_cmp,
                reason = "solve_l2r_l1l2_svc compares alpha to 0 and to the C bound"
            )]
            {
                if alpha_i == 0.0 {
                    if g > pgmax_old {
                        active_size = active_size.checked_sub(1).ok_or_else(Error::overflow)?;
                        swap_at(&mut states, s, active_size)?;
                        continue;
                    } else if g < 0.0 {
                        pg = g;
                    }
                } else if alpha_i == bound {
                    if g < pgmin_old {
                        active_size = active_size.checked_sub(1).ok_or_else(Error::overflow)?;
                        swap_at(&mut states, s, active_size)?;
                        continue;
                    } else if g > 0.0 {
                        pg = g;
                    }
                } else {
                    pg = g;
                }
            }
            // Keep the source comparisons, including their NaN and zero rules.
            pgmax_new = if pgmax_new > pg { pgmax_new } else { pg };
            pgmin_new = if pgmin_new < pg { pgmin_new } else { pg };
            if pg.abs() > 1.0e-12 {
                let next = alpha_i - g / state.qd;
                let lower = if next > 0.0 { next } else { 0.0 };
                state.alpha = if lower < bound { lower } else { bound };
                sparse_axpy((state.alpha - alpha_i) * yi, state.row, w);
            }
            s = s.checked_add(1).ok_or_else(Error::overflow)?;
        }
        iter = iter.checked_add(1).ok_or_else(Error::overflow)?;
        if iter % 10 == 0 {
            progress(format_args!("."));
        }
        if pgmax_new - pgmin_new <= parameter.eps
            && pgmax_new.abs() <= parameter.eps
            && pgmin_new.abs() <= parameter.eps
        {
            if active_size == l {
                break;
            }
            active_size = l;
            progress(format_args!("*"));
            pgmax_old = f64::INFINITY;
            pgmin_old = f64::NEG_INFINITY;
            continue;
        }
        pgmax_old = pgmax_new;
        pgmin_old = pgmin_new;
        if pgmax_old <= 0.0 {
            pgmax_old = f64::INFINITY;
        }
        if pgmin_old >= 0.0 {
            pgmin_old = f64::NEG_INFINITY;
        }
    }
    let report = wanted();
    if report || parameter.w_recalc {
        // The sums below depend on the order of the rows.
        states.sort_unstable_by_key(|state| state.number);
    }
    if report {
        let mut value = 0.0;
        for weight in &*w {
            value += weight * weight;
        }
        let mut support = 0_usize;
        for state in &states {
            let (diag, _) = row_limits(state.number, state.y)?;
            value += state.alpha * (state.alpha * diag - 2.0);
            support = support.saturating_add(usize::from(state.alpha > 0.0));
        }
        progress(format_args!("\noptimization finished, #iter = {iter}\n"));
        progress(format_args!(
            "Objective value = {}\n",
            Fixed(value / 2.0, 6)
        ));
        progress(format_args!("nSV = {support}\n"));
    }
    if parameter.w_recalc {
        w.fill(0.0);
        for state in &states {
            if state.alpha > 0.0 {
                sparse_axpy(state.y * state.alpha, state.row, w);
            }
        }
    }
    Ok(iter)
}
