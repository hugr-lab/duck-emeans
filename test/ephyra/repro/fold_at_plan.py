"""Finding 3 (NOTES.md): emeans() with constant arguments runs its whole fit while DuckDB plans the query.

Expected (README, Limits; docs, settings): "Every function that fits stops when its query is interrupted ... or
passes max_execution_time". A fit evaluated at plan time is not bounded by max_execution_time (DuckDB enforces the
deadline only during execution), and EXPLAIN / PREPARE pay for the full fit.

Fails on commit 7a293e5. Run: uv run --no-project --with duckdb==2.0.0 python -I repro/fold_at_plan.py <extension> <duckdb CLI>
"""
import sys
import time

import duckdb

con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
con.execute(f"LOAD '{sys.argv[1]}'")
failures = []

# 1. EXPLAIN shows the fit's result folded into the plan: the fit ran during planning.
plan = "\n".join(r[1] for r in con.execute("EXPLAIN SELECT emeans([[0, 0], [10, 10]], 1)").fetchall())
if "'centroids'" in plan:
    failures.append("EXPLAIN SELECT emeans(<constant>, 1) shows the fitted result folded into the plan")

# 2. In the DuckDB CLI a constant fit that takes ~12 s ignores a 1 s max_execution_time: it ends with the deadline
# error only after the whole fit. (From Python the deadline does stop it, after ~1 s.)
import subprocess

big = "list_transform(range(3), lambda i: list_transform(range(4000), lambda j: (i * j)::DOUBLE))"
script = f"LOAD '{sys.argv[1]}';\nSET max_execution_time = 1000;\nSELECT (emeans({big}, 3, 2e5, 0)).n_splits;\n"
start = time.time()
subprocess.run([sys.argv[2], "-unsigned"], input=script, text=True, capture_output=True, timeout=120)
elapsed = time.time() - start
if elapsed > 3.0:
    failures.append(f"duckdb CLI: a constant 2e5-epoch fit ran {elapsed:.1f} s under max_execution_time = 1000 ms")

for f in failures:
    print("FAIL:", f)
print("ok" if not failures else f"{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
