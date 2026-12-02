//! P0 and P6 (NOTES.md): emeans_trace(..., 'lloyd', ...) is Lloyd's k-means. From each recorded frame, the next
//! one is one Lloyd iteration of a local reference: every training row to its nearest centroid (ties to the
//! lower index), every centroid with rows to their mean, an empty cluster where it was. The MSE of a frame is the
//! mean squared distance of the rows to their nearest centroid of that frame.
//!
//! Source: emeans_trace.c, "'lloyd' uses full batches and a constant step of 1", no revival; docs/ALGORITHM.md,
//! "With α = 1 this is N_j = n_j and c_j = s_j / n_j, one Lloyd step".
use emeans_ephyra::driver::{check_crash, fail, Script};
use emeans_ephyra::{f64s, fits, rows_sql, Fit};

fn sq(x: &[f32], c: &[f32]) -> f64 {
    x.iter().zip(c).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum()
}

/// One Lloyd step from `cs`; None when a row is within float32 rounding of two centroids (the kernel decides such a
/// near-tie in float32, docs/ALGORITHM.md, so the step is not compared).
fn lloyd_step(rows: &[Vec<f32>], cs: &[Vec<f32>]) -> Option<(Vec<Vec<f32>>, f64)> {
    let d = cs[0].len();
    let mut sums = vec![vec![0f64; d]; cs.len()];
    let mut counts = vec![0usize; cs.len()];
    let mut mse = 0.0;
    for r in rows {
        let dist: Vec<f64> = cs.iter().map(|c| sq(r, c)).collect();
        let best = dist.iter().cloned().fold(f64::INFINITY, f64::min);
        let j = dist.iter().position(|v| *v == best).unwrap();
        let scale = 1.0 + r.iter().chain(cs.iter().flatten()).fold(0f64, |a, v| a.max((*v as f64).powi(2)));
        // identical centroids get bit-identical float32 scores, so the kernel's strict `<` keeps the lower index:
        // only a near-tie between different centroids is undecided
        if dist.iter().enumerate().any(|(i, v)| i != j && cs[i] != cs[j] && (*v - best).abs() <= 1e-6 * scale) {
            return None;
        }
        counts[j] += 1;
        for t in 0..d {
            sums[j][t] += r[t] as f64;
        }
        mse += best;
    }
    let next = cs
        .iter()
        .enumerate()
        .map(|(j, c)| if counts[j] == 0 { c.clone() } else { sums[j].iter().map(|s| (s / counts[j] as f64) as f32).collect() })
        .collect();
    Some((next, mse / rows.len() as f64))
}

fn centroids(frame: &serde_json::Value) -> Vec<Vec<f32>> {
    frame["centroids"].as_array().expect("centroids").iter().map(|c| f64s(c).iter().map(|v| *v as f32).collect()).collect()
}

fn same(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.iter().zip(y).all(|(p, q)| (p - q).abs() <= 1e-5 * (1.0 + p.abs().max(q.abs()))))
}

fn check(f: &Fit) {
    // Integral epochs: Lloyd runs one iteration per epoch.
    let epochs = f.nepochs.map_or(3.0, |t| t.ceil().max(1.0));
    let mut s = Script::new();
    let sec = s.section(&format!(
        "SELECT emeans_trace({}, NULL, {}, {epochs:?}, {}, 'lloyd', NULL, NULL, NULL) AS t",
        rows_sql(&f.rows, "DOUBLE"),
        f.k,
        f.seed.unwrap_or(1234)
    ));
    let out = s.run();
    check_crash(&out);
    if !out.pre.errs.is_empty() || !out.sections[sec].errs.is_empty() {
        fail("p6:error", &format!("{f:?}\n{:?} {:?}\n{}", out.pre.errs, out.sections[sec].errs, out.script));
    }
    let t = out.sections[sec].row()["t"].clone();
    let frames = t["frames"].as_array().expect("frames").clone();
    if t["batch_size"].as_u64() != Some(f.rows.len() as u64) || t["alpha0"].as_f64() != Some(1.0) {
        fail("p6:not_full_batch_step_one", &format!("{f:?}\n{t}"));
    }
    // frames: the start, one per iteration, and the final (closing) one
    if frames.len() != epochs as usize + 2 {
        fail("p6:frame_count", &format!("{f:?}\nexpected {} frames, got {}\n{t}", epochs as usize + 2, frames.len()));
    }
    let mut skipped = false;
    for i in 1..frames.len() {
        let prev = centroids(&frames[i - 1]);
        let cur = centroids(&frames[i]);
        let Some((next, mse)) = lloyd_step(&f.rows, &prev) else {
            skipped = true;
            continue;
        };
        let train_mse = frames[i - 1]["train_mse"].as_f64().expect("train_mse");
        if (train_mse - mse).abs() > 1e-6 * (1.0 + mse) {
            fail("p6:train_mse", &format!("{f:?}\nframe {}: train_mse {train_mse}, reference {mse}\n{t}", i - 1));
        }
        // the final frame repeats the last iteration: the closing means of the last pass are its means
        let expected = if i == frames.len() - 1 { prev.clone() } else { next };
        if !same(&cur, &expected) {
            fail("p6:not_a_lloyd_step", &format!("{f:?}\nframe {i}: {cur:?}\nreference: {expected:?}\nfrom {prev:?}\n{t}"));
        }
    }
    ephyra::classify(skipped, "a near-tie step not compared");
}

#[ephyra::test(gen = fits(), tests = 300, failures = 10)]
fn trace_lloyd_is_lloyd(f: Fit) {
    check(&f);
}
