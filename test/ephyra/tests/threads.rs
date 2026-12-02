//! P0, P3 and P7 (NOTES.md): the result does not depend on the thread count, also for batches large enough to be
//! split; emeans_stream's counts add up to the rows and its run has the recipe's passes.
//!
//! README, Limits: "The result does not depend on the thread count"; docs, settings: "The result is the same bits
//! on any number of threads"; docs, stream: "The same seed gives the same result, on any number of threads", and
//! n is "the rows assigned to the cluster in the closing pass" (a full pass).
use emeans_ephyra::driver::{check_crash, fail, Script};
use ephyra::prelude::*;
use std::ops::ControlFlow;

#[derive(Clone, Debug, PartialEq)]
struct Big {
    n: usize,
    d: usize,
    k: usize,
    /// rows that are NULL (every `nulls`-th row; 0 for none)
    nulls: usize,
    seed: u32,
    data_seed: u32,
    nepochs: f64,
    spherical: bool,
}

fn big(g: &mut Source) -> Big {
    // Half the cases take shapes whose batches the throughput law makes large enough to split (B·k·d ≥ 8e6, two
    // parts or more); the rest any shape, small ones included.
    let split = g.bool();
    let n = if split { *g.pick(&[40000usize, 60000]) } else { *g.pick(&[3000usize, 20000, 60000]) };
    let d = if split { *g.pick(&[32usize, 64]) } else { *g.pick(&[2usize, 8, 32, 64]) };
    Big {
        n,
        d,
        k: if split { *g.pick(&[64usize, 128]) } else { *g.pick(&[2usize, 16, 64, 128]) },
        nulls: *g.pick(&[0usize, 0, 7]),
        seed: g.int(0u32..=999),
        data_seed: g.int(0u32..=999),
        nepochs: *g.pick(&[1.0, 2.0, 2.5]),
        spherical: g.bool_with(0.3),
    }
}

fn shrink_big(b: &Big, visit: &mut dyn FnMut(Big) -> ControlFlow<()>) -> ControlFlow<()> {
    if b.spherical {
        visit(Big { spherical: false, ..b.clone() })?;
    }
    if b.nulls > 0 {
        visit(Big { nulls: 0, ..b.clone() })?;
    }
    if b.n > 3000 {
        visit(Big { n: 3000, ..b.clone() })?;
    }
    if b.k > 2 {
        visit(Big { k: 2, ..b.clone() })?;
    }
    if b.d > 2 {
        visit(Big { d: 2, ..b.clone() })?;
    }
    ControlFlow::Continue(())
}

fn cases() -> impl Gen<Value = Big> {
    (|g: &mut Source| big(g)).with_shrink(shrink_big)
}

fn check(b: &Big) {
    let func = if b.spherical { "emeans_spherical" } else { "emeans" };
    let stream = if b.spherical { "emeans_stream_spherical" } else { "emeans_stream" };
    // Clustered data: 16 centres plus noise, from a hash, so it is the same in every session.
    let null = if b.nulls > 0 { format!("CASE WHEN i % {} = 0 THEN NULL ELSE ", b.nulls) } else { "(".into() };
    let close = if b.nulls > 0 { " END" } else { ")" };
    let table = format!(
        "CREATE TABLE x AS SELECT i, {null}list_transform(range({d}), lambda t: \
         ((hash(i % 16, t, {ds}) % 1000) / 100.0 + (hash(i, t, {ds}) % 1000) / 1000.0)::FLOAT)::FLOAT[{d}]{close} AS v \
         FROM range({n}) r(i)",
        d = b.d,
        n = b.n,
        ds = b.data_seed
    );
    let args = format!("{}, {:?}, {}", b.k, b.nepochs, b.seed);
    let mut s = Script::new();
    s.stmt(&table);
    let mut secs = Vec::new();
    for threads in [1, 8] {
        s.stmt(&format!("SET threads = {threads}; SET emeans_threads = {threads}"));
        secs.push((
            threads,
            s.section(&format!("SELECT {func}(list(v ORDER BY i) FILTER (WHERE v IS NOT NULL), {args}) AS r FROM x")),
            s.section(&format!("SELECT emeans_agg(v, {args}) AS r FROM x")),
            s.section(&format!(
                "SELECT list(struct_pack(cluster, centroid, n, run) ORDER BY cluster) AS r FROM {stream}('SELECT v FROM x', {}, nepochs := {:?}, seed := {})",
                b.k, b.nepochs, b.seed
            )),
        ));
    }
    let recipe = s.section(&format!("SELECT emeans_recipe(count(v), {}, {}, {:?}) AS r FROM x", b.k, b.d, b.nepochs));
    let out = s.run();
    check_crash(&out);
    if !out.pre.errs.is_empty() {
        fail("p3:setup_error", &format!("{b:?}\n{:?}\n{}", out.pre.errs, out.script));
    }
    let mut results: Vec<[serde_json::Value; 3]> = Vec::new();
    for (threads, a, g, st) in &secs {
        let mut r: Vec<serde_json::Value> = Vec::new();
        for (name, i) in [("emeans", *a), ("agg", *g), ("stream", *st)] {
            if !out.sections[i].errs.is_empty() {
                fail(&format!("p3:error:{name}"), &format!("{b:?}\nthreads {threads}: {:?}\n{}", out.sections[i].errs, out.script));
            }
            r.push(out.sections[i].row()["r"].clone());
        }
        results.push([r[0].clone(), r[1].clone(), r[2].clone()]);
    }
    for (i, name) in ["emeans", "agg", "stream"].iter().enumerate() {
        if results[0][i] != results[1][i] {
            fail(&format!("p3:{name}_depends_on_threads"), &format!("{b:?}\n1 thread: {}\n8 threads: {}", results[0][i], results[1][i]));
        }
    }
    // P7: the stream's counts and passes
    let recipe = out.sections[recipe].row()["r"].clone();
    let rows = b.n - if b.nulls > 0 { b.n.div_ceil(b.nulls) } else { 0 };
    let clusters = results[0][2].as_array().expect("clusters");
    let total: u64 = clusters.iter().map(|c| c["n"].as_u64().unwrap_or(0)).sum();
    let run = &clusters[0]["run"];
    if clusters.len() != b.k || total != rows as u64 || run["n"].as_u64() != Some(rows as u64) {
        fail("p7:stream_counts", &format!("{b:?}\nexpected {} clusters over {rows} rows; got {} clusters, sum(n) {total}, run.n {}", b.k, clusters.len(), run["n"]));
    }
    if run["obj"].as_array().map(Vec::len) != recipe["n_passes"].as_u64().map(|v| v as usize) {
        fail("p7:stream_passes", &format!("{b:?}\nrun {run}\nrecipe {recipe}"));
    }
    // Reach: a batch is split across threads only with at least 4 million units of work per part.
    let batch = results[0][0]["batch_size"].as_u64().unwrap_or(0) as f64;
    ephyra::classify(batch * b.k as f64 * b.d as f64 >= 8e6, "emeans() batches split across threads");
    ephyra::classify(b.nulls > 0, "NULL rows");
}

#[ephyra::test(gen = cases(), tests = 40, failures = 10)]
fn same_result_on_any_number_of_threads(b: Big) {
    check(&b);
}
