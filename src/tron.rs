// SPDX-License-Identifier: BSD-3-Clause
//! LIBLINEAR 2.50 uses NEWTON with line search, not the older TRON method.

#![expect(
    clippy::many_single_char_names,
    reason = "The C solver uses these short names"
)]

use crate::{
    Error,
    blas::{daxpy, dnrm2, dscal},
    messages::{Scientific, progress},
};

pub(crate) trait Objective {
    fn fun(&mut self, w: &[f64]) -> f64;
    fn grad(&mut self, w: &[f64], g: &mut [f64]);
    fn get_diag_preconditioner(&self, m: &mut [f64]);
    fn hv(&self, s: &[f64], hs: &mut [f64]);
    fn linesearch_and_update(&mut self, w: &mut [f64], s: &[f64], f: &mut f64, g: &[f64]) -> f64;
}

pub(crate) type Dot = fn(&[f64], &[f64]) -> Result<f64, Error>;

const MAX_ITER: u32 = 1000;

pub(crate) fn newton(
    objective: &mut impl Objective,
    w: &mut [f64],
    eps: f64,
    dot: Dot,
) -> Result<(), Error> {
    let n = w.len();
    let mut s = vec![0.0; n];
    let mut r = vec![0.0; n];
    let mut g = vec![0.0; n];
    let mut m = vec![0.0; n];
    let w0 = vec![0.0; n];
    objective.fun(&w0);
    objective.grad(&w0, &mut g);
    let gnorm0 = dnrm2(&g);
    let mut f = objective.fun(w);
    objective.grad(w, &mut g);
    let gnorm = dnrm2(&g);
    progress(format_args!(
        "init f {:5} |g| {:5}\n",
        Scientific(f, 3),
        Scientific(gnorm, 3)
    ));
    if gnorm <= eps * gnorm0 {
        return Ok(());
    }
    for iter in 1..=MAX_ITER {
        // C prints this after its loop, also if the last round stops early.
        let report_limit = || {
            if iter == MAX_ITER {
                progress(format_args!(
                    "\nWARNING: reaching max number of Newton iterations\n"
                ));
            }
        };
        objective.get_diag_preconditioner(&mut m);
        for value in &mut m {
            *value = (1.0 - 0.01) + 0.01 * *value;
        }
        let cg_iter = pcg(objective, &g, &m, &mut s, &mut r, dot)?;
        let fold = f;
        let step_size = objective.linesearch_and_update(w, &s, &mut f, &g);
        if step_size == 0.0 {
            progress(format_args!("WARNING: line search fails\n"));
            report_limit();
            break;
        }
        objective.grad(w, &mut g);
        let gnorm = dnrm2(&g);
        progress(format_args!(
            "iter {iter:2} f {:5} |g| {:5} CG {cg_iter:3} step_size {:4} \n",
            Scientific(f, 3),
            Scientific(gnorm, 3),
            Scientific(step_size, 2)
        ));
        if gnorm <= eps * gnorm0 {
            report_limit();
            break;
        }
        if f < -1.0e32 {
            progress(format_args!("WARNING: f < -1.0e+32\n"));
            report_limit();
            break;
        }
        let actred = fold - f;
        if actred.abs() <= 1.0e-12 * f.abs() {
            progress(format_args!("WARNING: actred too small\n"));
            report_limit();
            break;
        }
        report_limit();
    }
    Ok(())
}

/// Solve for the Newton step `s` and return the number of steps.
fn pcg(
    objective: &impl Objective,
    g: &[f64],
    m: &[f64],
    s: &mut [f64],
    r: &mut [f64],
    dot: Dot,
) -> Result<usize, Error> {
    let n = g.len();
    same_len(n, m.len())?;
    same_len(n, s.len())?;
    same_len(n, r.len())?;
    let mut d = vec![0.0; n];
    let mut hd = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut q = 0.0;
    for ((((slot_s, slot_r), &gradient), &precond), (slot_z, slot_d)) in s
        .iter_mut()
        .zip(r.iter_mut())
        .zip(g)
        .zip(m)
        .zip(z.iter_mut().zip(d.iter_mut()))
    {
        *slot_s = 0.0;
        *slot_r = -gradient;
        *slot_z = *slot_r / precond;
        *slot_d = *slot_z;
    }
    let mut ztr = dot(&z, r)?;
    let g_minv_norm = ztr.sqrt();
    let root = g_minv_norm.sqrt();
    let cgtol = if 0.5 < root { 0.5 } else { root };
    let limit = n.max(5);
    let mut steps = limit;
    for cg_iter in 1..=limit {
        objective.hv(&d, &mut hd);
        let dhd = dot(&d, &hd)?;
        if dhd <= 1.0e-16 {
            steps = cg_iter;
            break;
        }
        let mut alpha = ztr / dhd;
        daxpy(alpha, &d, s)?;
        alpha = -alpha;
        daxpy(alpha, &hd, r)?;
        let residual_dot = dot(s, r)?;
        let gradient_dot = dot(s, g)?;
        let newq = -0.5 * (residual_dot - gradient_dot);
        let qdiff = newq - q;
        if newq <= 0.0 && qdiff <= 0.0 {
            let count =
                f64::from(u32::try_from(cg_iter).map_err(|_| Error::Count { count: cg_iter })?);
            if count * qdiff >= cgtol * newq {
                steps = cg_iter;
                break;
            }
        } else {
            progress(format_args!(
                "WARNING: quadratic approximation > 0 or increasing in CG\n"
            ));
            steps = cg_iter;
            break;
        }
        q = newq;
        for (slot_z, (&residual, &precond)) in z.iter_mut().zip(r.iter().zip(m)) {
            *slot_z = residual / precond;
        }
        let znewtrnew = dot(&z, r)?;
        let beta = znewtrnew / ztr;
        dscal(beta, &mut d);
        daxpy(1.0, &z, &mut d)?;
        ztr = znewtrnew;
    }
    if steps == limit {
        progress(format_args!(
            "WARNING: reaching maximal number of CG steps\n"
        ));
    }
    Ok(steps)
}

fn same_len(left: usize, right: usize) -> Result<(), Error> {
    if left == right {
        Ok(())
    } else {
        Err(Error::Length { left, right })
    }
}
