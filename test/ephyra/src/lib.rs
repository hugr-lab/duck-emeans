//! Generators, shrinkers and SQL rendering shared by the properties in tests/ (NOTES.md has the list).
pub mod driver;

use ephyra::prelude::*;
use std::ops::ControlFlow;

/// Coordinates exact in float32 and in decimal literals (dyadic, small), so FLOAT, DOUBLE and integer
/// inputs carry the same values. Zeros, negatives, a large and a tiny-ish magnitude, and halves.
pub const POOL: &[f32] = &[0.0, 0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 3.0, -3.0, 0.25, 10.0, 100.0, -64.0, 1024.0, 0.125];
/// Integer coordinates, for the integer-list variant of P2.
pub const INT_POOL: &[f32] = &[0.0, 1.0, -1.0, 2.0, 3.0, -3.0, 10.0, 100.0, -64.0, 1024.0, 7.0];

#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub rows: Vec<Vec<f32>>,
    pub k: usize,
    /// None: the default (5)
    pub nepochs: Option<f64>,
    /// None: the default (1234)
    pub seed: Option<u32>,
    pub spherical: bool,
    /// every coordinate is an integer (the integer-list variant applies)
    pub integral: bool,
}

pub fn d(f: &Fit) -> usize {
    f.rows.first().map_or(0, Vec::len)
}

/// Rows around a few centres (so clusters exist), with exact duplicates, from the pools.
pub fn fit(g: &mut Source) -> Fit {
    let integral = g.bool_with(0.25);
    let pool = if integral { INT_POOL } else { POOL };
    let d = g.int(1usize..=5);
    let n = if g.bool_with(0.1) { g.int(1usize..=3) } else { g.int(4usize..=40) };
    let ncentres = g.int(1usize..=4);
    let centres: Vec<Vec<f32>> = (0..ncentres).map(|_| (0..d).map(|_| *g.pick(pool)).collect()).collect();
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(n);
    for _ in 0..n {
        if !rows.is_empty() && g.bool_with(0.15) {
            let r = rows[g.index(rows.len())].clone();
            rows.push(r);
            continue;
        }
        let c = &centres[g.index(centres.len())];
        let jitter = if integral { [0.0f32, 1.0, -1.0] } else { [0.0f32, 0.5, -0.25] };
        rows.push(c.iter().map(|v| v + *g.pick(&jitter)).collect());
    }
    let k = g.int(1usize..=n.min(8));
    let nepochs = if g.bool_with(0.5) { None } else { Some(*g.pick(&[0.5, 1.0, 1.5, 2.0, 3.0, 7.0])) };
    let seed = if g.bool_with(0.5) { None } else { Some(g.int(0u32..=5000)) };
    Fit { rows, k, nepochs, seed, spherical: g.bool_with(0.3), integral }
}

pub fn shrink_fit(f: &Fit, visit: &mut dyn FnMut(Fit) -> ControlFlow<()>) -> ControlFlow<()> {
    if f.nepochs.is_some() {
        visit(Fit { nepochs: None, ..f.clone() })?;
    }
    if f.seed.is_some() {
        visit(Fit { seed: None, ..f.clone() })?;
    }
    if f.spherical {
        visit(Fit { spherical: false, ..f.clone() })?;
    }
    if f.k > 1 {
        visit(Fit { k: f.k - 1, ..f.clone() })?;
    }
    if f.rows.len() > f.k {
        for i in 0..f.rows.len() {
            let mut n = f.clone();
            n.rows.remove(i);
            visit(n)?;
        }
    }
    if d(f) > 1 {
        for t in 0..d(f) {
            let mut n = f.clone();
            for r in &mut n.rows {
                r.remove(t);
            }
            visit(n)?;
        }
    }
    for i in 0..f.rows.len() {
        for t in 0..d(f) {
            if f.rows[i][t] != 0.0 {
                let mut n = f.clone();
                n.rows[i][t] = 0.0;
                visit(n)?;
            }
        }
    }
    ControlFlow::Continue(())
}

pub fn fits() -> impl Gen<Value = Fit> {
    (|g: &mut Source| fit(g)).with_shrink(shrink_fit)
}

/// A float32 as an exact SQL literal (the pools are dyadic, so Rust's shortest form is exact).
pub fn num(v: f32) -> String {
    if v == v.trunc() && v.abs() < 1e7 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// The rows as a list literal of `ty` vectors: `FLOAT`, `DOUBLE`, `INTEGER` (lists) or `ARRAY` (FLOAT[d]).
pub fn rows_sql(rows: &[Vec<f32>], ty: &str) -> String {
    let body = rows.iter().map(|r| format!("[{}]", r.iter().map(|v| num(*v)).collect::<Vec<_>>().join(", "))).collect::<Vec<_>>().join(", ");
    let d = rows.first().map_or(0, Vec::len);
    match ty {
        "ARRAY" => format!("[{body}]::FLOAT[{d}][]"),
        t => format!("[{body}]::{t}[][]"),
    }
}

/// `emeans(x, k [, nepochs [, seed]])` with NULLs for the defaults.
pub fn fit_sql(f: &Fit, ty: &str) -> String {
    let func = if f.spherical { "emeans_spherical" } else { "emeans" };
    let nepochs = f.nepochs.map_or("NULL".to_string(), |v| format!("{v:?}"));
    let seed = f.seed.map_or("NULL".to_string(), |v| v.to_string());
    format!("SELECT {func}({}, {}, {nepochs}::DOUBLE, {seed}::BIGINT) AS r", rows_sql(&f.rows, ty), f.k)
}

/// A JSON number or numeric list as f64s.
pub fn f64s(v: &serde_json::Value) -> Vec<f64> {
    v.as_array().expect("a list").iter().map(|x| x.as_f64().expect("a number")).collect()
}
