//! P0 and P4 (NOTES.md): emeans_assign and emeans_assign_spherical against a brute-force reference.
//!
//! The reference computes in double from the float32 values. Allowed (docs/ALGORITHM.md): a near-tie may pick
//! another centroid than exact arithmetic, but the reported distance is the exact one to the reported label.
//! Expected (docs, assign page): "Equal distances go to the lower label."
use emeans_ephyra::driver::{check_crash, fail, Script};
use emeans_ephyra::{num, POOL};
use ephyra::prelude::*;
use std::ops::ControlFlow;

#[derive(Clone, Debug, PartialEq)]
struct Assign {
    centroids: Vec<Vec<f32>>,
    queries: Vec<Vec<f32>>,
    spherical: bool,
    /// the centroids as a column of a table (prepared per row) rather than a constant (prepared once)
    column: bool,
}

fn assign(g: &mut Source) -> Assign {
    let d = g.int(1usize..=4);
    let k = g.int(1usize..=6);
    let vec = |g: &mut Source| -> Vec<f32> { (0..d).map(|_| *g.pick(POOL)).collect() };
    let mut centroids: Vec<Vec<f32>> = (0..k).map(|_| vec(g)).collect();
    if k > 1 && g.bool_with(0.2) {
        // a duplicate centroid: equal distances by construction
        let i = g.index(k);
        let j = g.index(k);
        centroids[j] = centroids[i].clone();
    }
    let m = g.int(1usize..=10);
    let queries = (0..m)
        .map(|_| match g.int(0u8..=3) {
            // on a centroid
            0 => centroids[g.index(k)].clone(),
            // the midpoint of two centroids: an exact tie for those two
            1 => {
                let a = &centroids[g.index(k)];
                let b = &centroids[g.index(k)];
                a.iter().zip(b).map(|(x, y)| (x + y) / 2.0).collect()
            },
            _ => vec(g),
        })
        .collect();
    Assign { centroids, queries, spherical: g.bool_with(0.35), column: g.bool_with(0.4) }
}

fn shrink_assign(a: &Assign, visit: &mut dyn FnMut(Assign) -> ControlFlow<()>) -> ControlFlow<()> {
    if a.column {
        visit(Assign { column: false, ..a.clone() })?;
    }
    if a.queries.len() > 1 {
        for i in 0..a.queries.len() {
            let mut n = a.clone();
            n.queries.remove(i);
            visit(n)?;
        }
    }
    if a.centroids.len() > 1 {
        for i in 0..a.centroids.len() {
            let mut n = a.clone();
            n.centroids.remove(i);
            visit(n)?;
        }
    }
    let d = a.centroids[0].len();
    if d > 1 {
        for t in 0..d {
            let mut n = a.clone();
            n.centroids.iter_mut().chain(n.queries.iter_mut()).for_each(|v| {
                v.remove(t);
            });
            visit(n)?;
        }
    }
    ControlFlow::Continue(())
}

fn cases() -> impl Gen<Value = Assign> {
    (|g: &mut Source| assign(g)).with_shrink(shrink_assign)
}

fn lit(v: &[f32]) -> String {
    format!("[{}]", v.iter().map(|x| num(*x)).collect::<Vec<_>>().join(", "))
}

fn sq_dist(x: &[f32], c: &[f32]) -> f64 {
    x.iter().zip(c).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum()
}

/// The centroid's direction as the extension holds it: normalised, then stored as float32.
fn unit(c: &[f32]) -> Vec<f64> {
    let n = c.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
    c.iter().map(|v| if n == 0.0 { 0.0 } else { (*v as f64 / n) as f32 as f64 }).collect()
}

/// Every coordinate within 64 in magnitude: with the pools' dyadic values, the float32 kernel's scores
/// (‖c‖² − 2 x·c) are then exact, so a tie in exact arithmetic is a tie in the kernel too.
fn kernel_exact(a: &Assign) -> bool {
    a.centroids.iter().chain(&a.queries).flatten().all(|v| v.abs() <= 64.0)
}

fn check(a: &Assign) {
    let func = if a.spherical { "emeans_assign_spherical" } else { "emeans_assign" };
    let cs = format!("[{}]::DOUBLE[][]", a.centroids.iter().map(|c| lit(c)).collect::<Vec<_>>().join(", "));
    let qs = format!("[{}]::DOUBLE[][]", a.queries.iter().map(|q| lit(q)).collect::<Vec<_>>().join(", "));
    let mut s = Script::new();
    if a.column {
        s.stmt(&format!("CREATE TABLE cs AS SELECT {cs} AS c"));
    }
    let src = if a.column { "c" } else { cs.as_str() };
    let from = if a.column { ", cs" } else { "" };
    let sec = s.section(&format!(
        "SELECT list({func}(q, {src}) ORDER BY i) AS r FROM (SELECT unnest(range(len({qs}))) AS i, unnest({qs}) AS q){from}"
    ));
    let out = s.run();
    check_crash(&out);
    if !out.pre.errs.is_empty() || !out.sections[sec].errs.is_empty() {
        fail("p4:error", &format!("{a:?}\n{:?} {:?}\n{}", out.pre.errs, out.sections[sec].errs, out.script));
    }
    let row = out.sections[sec].row();
    let results = row["r"].as_array().expect("a list").clone();
    for (qi, (q, r)) in a.queries.iter().zip(&results).enumerate() {
        let label = r["label"].as_i64().expect("label") as usize;
        if label < 1 || label > a.centroids.len() {
            fail("p4:label_range", &format!("{a:?}\nquery {qi}: {r}"));
        }
        // score: smaller is better (squared distance, or minus the similarity)
        let scores: Vec<f64> = if a.spherical {
            a.centroids.iter().map(|c| -unit(c).iter().zip(q).map(|(u, x)| u * *x as f64).sum::<f64>()).collect()
        } else {
            a.centroids.iter().map(|c| sq_dist(q, c)).collect()
        };
        let best = scores.iter().cloned().fold(f64::INFINITY, f64::min);
        let got = scores[label - 1];
        let reported = if a.spherical { -r["similarity"].as_f64().expect("similarity") } else { r["sq_distance"].as_f64().expect("sq_distance") };
        let scale = 1.0 + best.abs().max(got.abs());
        if (reported - got).abs() > 1e-9 * scale {
            fail(&format!("p4:{func}:reported_not_exact"), &format!("{a:?}\nquery {qi}: reported {reported}, exact {got}\n{r}"));
        }
        if got > best + 1e-5 * scale {
            fail(&format!("p4:{func}:not_nearest"), &format!("{a:?}\nquery {qi}: label {label} scores {got}, best {best} ({scores:?})\n{r}"));
        }
        let lowest_tied = scores.iter().position(|v| *v == best).unwrap() + 1;
        let exact_tie = scores.iter().filter(|v| **v == best).count() > 1;
        // Finding 1 (NOTES.md): outside the exact regime float32 rounding of the kernel's scores may break an
        // exact tie towards a higher label (docs/ALGORITHM.md, near-ties), so the docs' "equal distances go to
        // the lower label" is checked only where the kernel's scores are exact.
        if exact_tie && got == best && label != lowest_tied && kernel_exact(a) {
            fail(&format!("p4:{func}:tie_not_lowest_label"), &format!("{a:?}\nquery {qi}: label {label}, tied lowest {lowest_tied} ({scores:?})\n{r}"));
        }
        ephyra::classify(exact_tie, "exact tie");
        ephyra::classify(exact_tie && kernel_exact(a), "exact tie, kernel exact");
    }
    ephyra::classify(a.column, "centroids as a column");
}

#[ephyra::test(gen = cases(), tests = 400, failures = 10)]
fn assign_against_reference(a: Assign) {
    check(&a);
}
