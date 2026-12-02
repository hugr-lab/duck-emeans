//! P0 and P5 (NOTES.md): emeans_cluster_id agrees with emeans_assign_point (vectors: emeans_assign) over
//! emeans_agg's centroids, row by row, and emeans_agg's result does not depend on the order of its rows.
//!
//! README: "The two agree: emeans_cluster_id(geom, k) OVER w is the label emeans_assign_point(geom,
//! (emeans_agg(geom, k) OVER w).centroids) gives" and "the result of a partition does not depend on the order of
//! its rows (the points are sorted before clustering)".
use emeans_ephyra::driver::{check_crash, fail, Script};
use emeans_ephyra::num;
use ephyra::prelude::*;
use std::ops::ControlFlow;

#[derive(Clone, Debug, PartialEq)]
enum Pt {
    Null,
    Empty,
    At(f32, f32),
}

#[derive(Clone, Debug, PartialEq)]
struct Spatial {
    /// (partition, point)
    rows: Vec<(u8, Pt)>,
    k: usize,
    /// 0 planar GEOMETRY, 1 GEOMETRY('OGC:CRS84'), 2 DOUBLE[] vectors
    kind: u8,
    seed: Option<u32>,
}

const PLANAR: &[f32] = &[0.0, 1.0, -1.0, 0.5, 2.0, 10.0, 10.5, -64.0, 100.0, 1024.0];
const LON: &[f32] = &[0.0, 179.5, -179.5, 180.0, -180.0, 90.0, 18.0, 18.5, -73.5, 10.0];
const LAT: &[f32] = &[0.0, 89.5, -89.5, 90.0, -90.0, 59.25, 59.5, 40.75, -33.75, 45.0];

fn spatial(g: &mut Source) -> Spatial {
    let kind = g.int(0u8..=2);
    let nparts = g.int(1u8..=3);
    let n = g.int(1usize..=30);
    let rows: Vec<(u8, Pt)> = (0..n)
        .map(|_| {
            let part = g.int(0..=nparts - 1);
            let pt = match g.int(0u8..=19) {
                0 if kind != 2 => Pt::Empty,
                0 | 1 => Pt::Null,
                _ if kind == 1 => Pt::At(*g.pick(LON), *g.pick(LAT)),
                _ => Pt::At(*g.pick(PLANAR), *g.pick(PLANAR)),
            };
            (part, pt)
        })
        .collect();
    let min_points = (0..nparts)
        .map(|p| rows.iter().filter(|(q, pt)| *q == p && matches!(pt, Pt::At(..))).count())
        .filter(|c| *c > 0)
        .min()
        .unwrap_or(1);
    let k = g.int(1usize..=min_points.clamp(1, 5));
    Spatial { rows, k, kind, seed: if g.bool() { Some(g.int(0u32..=999)) } else { None } }
}

fn shrink_spatial(s: &Spatial, visit: &mut dyn FnMut(Spatial) -> ControlFlow<()>) -> ControlFlow<()> {
    if s.seed.is_some() {
        visit(Spatial { seed: None, ..s.clone() })?;
    }
    if s.k > 1 {
        visit(Spatial { k: s.k - 1, ..s.clone() })?;
    }
    for i in 0..s.rows.len() {
        let mut n = s.clone();
        n.rows.remove(i);
        visit(n)?;
    }
    for i in 0..s.rows.len() {
        if s.rows[i].0 != 0 {
            let mut n = s.clone();
            n.rows[i].0 = 0;
            visit(n)?;
        }
    }
    ControlFlow::Continue(())
}

fn cases() -> impl Gen<Value = Spatial> {
    (|g: &mut Source| spatial(g)).with_shrink(shrink_spatial)
}

fn value(s: &Spatial, pt: &Pt) -> String {
    let ty = match s.kind {
        0 => "GEOMETRY",
        1 => "GEOMETRY('OGC:CRS84')",
        _ => "DOUBLE[]",
    };
    match (pt, s.kind) {
        (Pt::Null, _) => format!("NULL::{ty}"),
        (Pt::Empty, _) => format!("'POINT EMPTY'::{ty}"),
        (Pt::At(x, y), 2) => format!("[{}, {}]::DOUBLE[]", num(*x), num(*y)),
        (Pt::At(x, y), _) => format!("'POINT({} {})'::{ty}", num(*x), num(*y)),
    }
}

/// Partitions whose k exceeds their points are refused (as PostGIS does); the generator keeps k at or below the
/// smallest partition with points, so every partition with points must fit. A partition of only NULLs gives NULLs.
fn check(s: &Spatial) {
    let values =
        s.rows.iter().enumerate().map(|(i, (p, pt))| format!("({i}, {p}, {})", value(s, pt))).collect::<Vec<_>>().join(", ");
    let seed = s.seed.map_or("NULL".into(), |v| v.to_string());
    let args = format!("g, {}, NULL::DOUBLE, {seed}::BIGINT", s.k);
    let assign = if s.kind == 2 { "emeans_assign" } else { "emeans_assign_point" };
    let centroids = if s.kind == 2 { "c::FLOAT[][]" } else { "c" };
    let mut sc = Script::new();
    sc.stmt(&format!("CREATE TABLE p AS SELECT * FROM (VALUES {values}) t(id, part, g)"));
    let ids = sc.section(&format!(
        "SELECT list(c ORDER BY id) AS r FROM (SELECT id, emeans_cluster_id({args}) OVER (PARTITION BY part) AS c FROM p)"
    ));
    let via = sc.section(&format!(
        "SELECT list(l ORDER BY id) AS r FROM (SELECT id, ({assign}(g, {centroids})).label AS l \
         FROM (SELECT id, g, (emeans_agg({args}) OVER (PARTITION BY part)).centroids AS c FROM p))"
    ));
    let up = sc.section(&format!("SELECT list(a ORDER BY part) AS r FROM (SELECT part, emeans_agg({args} ORDER BY id) AS a FROM p GROUP BY part)"));
    let down =
        sc.section(&format!("SELECT list(a ORDER BY part) AS r FROM (SELECT part, emeans_agg({args} ORDER BY id DESC) AS a FROM p GROUP BY part)"));
    let out = sc.run();
    check_crash(&out);
    for (name, i) in [("cluster_id", ids), ("via_agg", via), ("agg_up", up), ("agg_down", down)] {
        if !out.pre.errs.is_empty() || !out.sections[i].errs.is_empty() {
            fail(&format!("p5:error:{name}"), &format!("{s:?}\n{:?} {:?}\n{}", out.pre.errs, out.sections[i].errs, out.script));
        }
    }
    let a = out.sections[ids].row()["r"].clone();
    let b = out.sections[via].row()["r"].clone();
    if a != b {
        fail(&format!("p5:cluster_id_vs_assign:kind{}", s.kind), &format!("{s:?}\ncluster_id: {a}\nvia agg:    {b}\n{}", out.script));
    }
    let u = out.sections[up].row()["r"].clone();
    let d = out.sections[down].row()["r"].clone();
    if u != d {
        fail(&format!("p5:agg_depends_on_row_order:kind{}", s.kind), &format!("{s:?}\nORDER BY id:      {u}\nORDER BY id DESC: {d}\n{}", out.script));
    }
    ephyra::classify(s.rows.iter().any(|(_, p)| !matches!(p, Pt::At(..))), "NULL or EMPTY point");
    ephyra::classify(s.kind == 1, "geographic");
    ephyra::classify(s.rows.iter().map(|r| r.0).max().unwrap_or(0) > 0, "several partitions");
}

#[ephyra::test(gen = cases(), tests = 300, failures = 10)]
fn cluster_id_agrees_and_order_free(s: Spatial) {
    check(&s);
}
