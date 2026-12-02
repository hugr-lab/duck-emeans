//! P0, P1 and P2 (NOTES.md): emeans() / emeans_spherical() do not crash, their labels and centroids satisfy the
//! closing-pass invariant, and FLOAT, DOUBLE, FLOAT[d] and integer inputs give the same result.
use emeans_ephyra::driver::{check_crash, fail, refusal, Script};
use emeans_ephyra::{d, f64s, fit_sql, fits, Fit};

/// Rows a pass of `rows` takes when nepochs < 1: round(nepochs * n), ties to even (recipe.h).
fn fractional_rows(n: usize, nepochs: f64) -> usize {
    let x = nepochs * n as f64;
    let r = x.round();
    (if (x - x.trunc() - 0.5).abs() < 1e-12 && r % 2.0 != 0.0 { r - 1.0 } else { r }) as usize
}

fn mean(rows: &[&Vec<f32>], d: usize, spherical: bool) -> Vec<f32> {
    let mut s = vec![0f64; d];
    for r in rows {
        for t in 0..d {
            s[t] += r[t] as f64;
        }
    }
    let m: Vec<f32> = s.iter().map(|v| (v / rows.len() as f64) as f32).collect();
    if !spherical {
        return m;
    }
    let norm = m.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
    if norm == 0.0 {
        m
    } else {
        m.iter().map(|v| (*v as f64 / norm) as f32).collect()
    }
}

fn close(a: f32, b: f32, scale: f32) -> bool {
    (a - b).abs() <= 1e-5 * (1.0 + scale)
}

/// P1 on one result.
fn closing_invariant(f: &Fit, r: &serde_json::Value, n_passes: usize) {
    let n = f.rows.len();
    let labels = r["labels"].as_array().expect("labels");
    if labels.len() != n {
        fail("p1:labels_length", &format!("{f:?}\n{r}"));
    }
    let skipped = labels.iter().filter(|l| l.is_null()).count();
    let expected_skipped = match f.nepochs {
        Some(t) if t < 1.0 => n - fractional_rows(n, t),
        _ => 0,
    };
    if skipped != expected_skipped {
        fail("p1:null_labels", &format!("{f:?}\nexpected {expected_skipped} NULL labels, got {skipped}\n{r}"));
    }
    let obj = r["obj"].as_array().expect("obj");
    if obj.len() != n_passes {
        fail("p1:obj_length", &format!("{f:?}\nexpected {n_passes}, got {}\n{r}", obj.len()));
    }
    let centroids = r["centroids"].as_array().expect("centroids");
    if centroids.len() != f.k {
        fail("p1:centroid_count", &format!("{f:?}\n{r}"));
    }
    let d = d(f);
    for (j, c) in centroids.iter().enumerate() {
        let c: Vec<f32> = f64s(c).iter().map(|v| *v as f32).collect();
        if c.len() != d {
            fail("p1:centroid_dimension", &format!("{f:?}\n{r}"));
        }
        let members: Vec<&Vec<f32>> =
            labels.iter().zip(&f.rows).filter(|(l, _)| l.as_i64() == Some(j as i64 + 1)).map(|(_, row)| row).collect();
        for l in labels.iter().filter_map(|l| l.as_i64()) {
            if l < 1 || l > f.k as i64 {
                fail("p1:label_range", &format!("{f:?}\nlabel {l}\n{r}"));
            }
        }
        if members.is_empty() {
            continue;
        }
        let m = mean(&members, d, f.spherical);
        let scale = m.iter().fold(0f32, |a, v| a.max(v.abs()));
        if !c.iter().zip(&m).all(|(a, b)| close(*a, *b, scale)) {
            let sig = if f.spherical { "p1:spherical_centroid_not_closing_mean" } else { "p1:centroid_not_closing_mean" };
            fail(sig, &format!("{f:?}\ncluster {} has {} rows, mean {m:?}, centroid {c:?}\n{r}", j + 1, members.len()));
        }
    }
}

fn check(f: &Fit) {
    let mut s = Script::new();
    let types: Vec<&str> = if f.integral { vec!["FLOAT", "DOUBLE", "ARRAY", "INTEGER"] } else { vec!["FLOAT", "DOUBLE", "ARRAY"] };
    let sections: Vec<usize> = types.iter().map(|t| s.section(&fit_sql(f, t))).collect();
    let nepochs = f.nepochs.unwrap_or(5.0);
    let recipe = s.section(&format!("SELECT emeans_recipe({}, {}, {}, {nepochs:?}) AS r", f.rows.len(), f.k, d(f)));
    let out = s.run();
    check_crash(&out);
    if !out.pre.errs.is_empty() {
        fail("setup_error", &format!("{:?}\n{}", out.pre.errs, out.script));
    }
    // The one refusal a valid-looking input may meet: a fractional single pass that rounds to no rows.
    let zero_rows = f.nepochs.is_some_and(|t| t < 1.0 && fractional_rows(f.rows.len(), t) == 0);
    for (t, &i) in types.iter().zip(&sections) {
        let errs = &out.sections[i].errs;
        if zero_rows && errs.len() == 1 && errs[0].1.contains("nepochs * n rounds to zero rows") {
            continue;
        }
        if !errs.is_empty() || zero_rows {
            fail(&format!("error:{t}"), &format!("{f:?}\nzero rows expected: {zero_rows}\n{errs:?}\n{}", out.script));
        }
    }
    if zero_rows {
        refusal("zero_rows", f);
        ephyra::classify(true, "refused: rounds to zero rows");
        return;
    }
    let n_passes = out.sections[recipe].row()["r"]["n_passes"].as_u64().expect("n_passes") as usize;
    let base = out.sections[sections[0]].row()["r"].clone();
    closing_invariant(f, &base, n_passes);
    // P2: every other type gives the FLOAT result exactly
    for (t, &i) in types.iter().zip(&sections).skip(1) {
        let r = out.sections[i].row()["r"].clone();
        if r != base {
            fail(&format!("p2:{t}_differs_from_float"), &format!("{f:?}\nFLOAT: {base}\n{t}: {r}"));
        }
    }
    ephyra::classify(f.nepochs.is_some_and(|t| t < 1.0), "fractional single pass");
    ephyra::classify(f.spherical, "spherical");
    ephyra::classify(base["n_splits"].as_i64().unwrap_or(0) > 0, "revival split a cluster");
}

#[ephyra::test(gen = fits(), tests = 300, failures = 10)]
fn fit_closing_and_types(f: Fit) {
    check(&f);
}
