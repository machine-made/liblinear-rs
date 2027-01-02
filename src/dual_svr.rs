// SPDX-License-Identifier: BSD-3-Clause
//! Dual coordinate descent from `solve_l2r_l1l2_svr`.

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

/// What one step reads and writes for a row. The values move with the row in
/// each shuffle, as in `dual_l1l2_svc`.
struct State<'a> {
    row: &'a [Feature],
    y: f64,
    /// The squared norm of the row.
    qd: f64,
    beta: f64,
    /// The row number before the shuffles.
    number: usize,
}

#[expect(clippy::too_many_lines, reason = "Keep the source loop in one place")]
pub(crate) fn solve(
    rows: &[&[Feature]],
    y: &[f64],
    parameter: &Parameter,
    w: &mut [f64],
    row_costs: Option<&[f64]>,
    random: &mut dyn FnMut() -> u32,
    mutated: bool,
) -> Result<usize, Error> {
    let l = rows.len();
    same_len(y.len(), l)?;
    let p = if mutated {
        parameter.p * 0.5
    } else {
        parameter.p
    };
    let limits = |cost: f64| {
        if parameter.solver_type == SolverType::L2rL1lossSvrDual {
            (0.0, cost)
        } else {
            (0.5 / cost, f64::INFINITY)
        }
    };
    let shared = limits(parameter.c);
    // Each beta starts at 0. C still adds 0 * feature to w, which turns NaN or inf into NaN.
    w.fill(0.0);
    let mut states = Vec::with_capacity(l);
    for (number, (row, &y)) in rows.iter().zip(y).enumerate() {
        let mut qd = 0.0;
        for feature in *row {
            qd += feature.value * feature.value;
        }
        sparse_axpy(0.0, row, w);
        states.push(State {
            row,
            y,
            qd,
            beta: 0.0,
            number,
        });
    }
    let mut active_size = l;
    let mut gmax_old = f64::INFINITY;
    let mut gnorm1_init = -1.0;
    let mut iter = 0usize;
    while iter < 300 {
        let mut gmax_new = 0.0;
        let mut gnorm1_new = 0.0;
        shuffle_prefix(&mut states, active_size, random)?;
        let mut s = 0;
        while s < active_size {
            if let [_, next, ..] = states.get(s..active_size).unwrap_or_default() {
                load_early(next.row);
            }
            let state = at_mut(&mut states, s)?;
            let beta_i = state.beta;
            let (lambda, upper_bound) = match row_costs {
                Some(costs) => limits(*at(costs, state.number)?),
                None => shared,
            };
            let mut g = -state.y + lambda * beta_i;
            let h = state.qd + lambda;
            g += sparse_dot(w, state.row);
            let gp = g + p;
            let gn = g - p;
            let mut violation = 0.0;
            if beta_i == 0.0 {
                if gp < 0.0 {
                    violation = -gp;
                } else if gn > 0.0 {
                    violation = gn;
                } else if gp > gmax_old && gn < -gmax_old {
                    active_size = active_size.checked_sub(1).ok_or_else(Error::overflow)?;
                    swap_at(&mut states, s, active_size)?;
                    continue;
                }
            } else if beta_i >= upper_bound {
                if gp > 0.0 {
                    violation = gp;
                } else if gp < -gmax_old {
                    active_size = active_size.checked_sub(1).ok_or_else(Error::overflow)?;
                    swap_at(&mut states, s, active_size)?;
                    continue;
                }
            } else if beta_i <= -upper_bound {
                if gn < 0.0 {
                    violation = -gn;
                } else if gn > gmax_old {
                    active_size = active_size.checked_sub(1).ok_or_else(Error::overflow)?;
                    swap_at(&mut states, s, active_size)?;
                    continue;
                }
            } else if beta_i > 0.0 {
                violation = gp.abs();
            } else {
                violation = gn.abs();
            }
            // Keep the C comparison for NaN and signed zero.
            gmax_new = if gmax_new > violation {
                gmax_new
            } else {
                violation
            };
            gnorm1_new += violation;
            let mut d = if gp < h * beta_i {
                -gp / h
            } else if gn > h * beta_i {
                -gn / h
            } else {
                -beta_i
            };
            if d.abs() < 1.0e-12 {
                s = s.checked_add(1).ok_or_else(Error::overflow)?;
                continue;
            }
            let next = beta_i + d;
            let lower = if next > -upper_bound {
                next
            } else {
                -upper_bound
            };
            state.beta = if lower < upper_bound {
                lower
            } else {
                upper_bound
            };
            d = state.beta - beta_i;
            if d != 0.0 {
                sparse_axpy(d, state.row, w);
            }
            s = s.checked_add(1).ok_or_else(Error::overflow)?;
        }
        if iter == 0 {
            gnorm1_init = gnorm1_new;
        }
        iter = iter.checked_add(1).ok_or_else(Error::overflow)?;
        if iter % 10 == 0 {
            progress(format_args!("."));
        }
        if gnorm1_new <= parameter.eps * gnorm1_init {
            if active_size == l {
                break;
            }
            active_size = l;
            progress(format_args!("*"));
            gmax_old = f64::INFINITY;
            continue;
        }
        gmax_old = gmax_new;
    }
    if wanted() {
        // The sum depends on the order of the rows.
        states.sort_unstable_by_key(|state| state.number);
        let mut value = 0.0;
        for weight in &*w {
            value += weight * weight;
        }
        value *= 0.5;
        let mut support = 0_usize;
        for state in &states {
            let lambda = match row_costs {
                Some(costs) => limits(*at(costs, state.number)?).0,
                None => shared.0,
            };
            let beta = state.beta;
            value += p * beta.abs() - state.y * beta + 0.5 * lambda * beta * beta;
            support = support.saturating_add(usize::from(beta != 0.0));
        }
        progress(format_args!("\noptimization finished, #iter = {iter}\n"));
        progress(format_args!("Objective value = {}\n", Fixed(value, 6)));
        progress(format_args!("nSV = {support}\n"));
    }
    Ok(iter)
}
