"""Solve per-variety repeat factors so the training mix matches the test variety mix.

Source: competition code, originally `src/data/solve_variety_balance.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Solve for per-variety oversampling multipliers that get train-set variety shares as
close as possible to the TRUE test distribution (azz 30.4%, nhi 33.7%, nhw 35.9%).

Context: a single global `dev_train_repeat` cannot balance azz and nhw simultaneously
because they have different base clip counts (119 vs 68) but similar target shares, and
nhi has no oversampling knob at all (fixed at 2,681 Tetelancingo rows). This needs
per-variety multipliers, which is a real change to prepare_data.py's DataRecipe, not just
a bigger --dev-train-repeat flag.
"""

TETEL_NHI = 2681
AZZ_CLIPS = 119
NHW_CLIPS = 68
TARGET = {"azz": 0.304, "nhi": 0.337, "nhw": 0.359}

best = None
for azz_r in range(1, 40):
    for nhw_r in range(1, 60):
        azz = AZZ_CLIPS * azz_r
        nhw = NHW_CLIPS * nhw_r
        nhi = TETEL_NHI
        total = azz + nhi + nhw
        shares = {"azz": azz / total, "nhi": nhi / total, "nhw": nhw / total}
        err = sum((shares[v] - TARGET[v]) ** 2 for v in TARGET)
        if best is None or err < best[0]:
            best = (err, azz_r, nhw_r, dict(shares), total)

err, azz_r, nhw_r, shares, total = best
print(f"best: azz_repeat={azz_r} nhw_repeat={nhw_r}")
print(f"shares: azz={shares['azz']:.3f} nhi={shares['nhi']:.3f} nhw={shares['nhw']:.3f}")
print(f"target: azz={TARGET['azz']} nhi={TARGET['nhi']} nhw={TARGET['nhw']}")
print(f"total rows: {total}")

# Also show a few nearby options for a sanity check / manual override choice
print("\nNearby candidates:")
candidates = []
for azz_r in range(1, 40):
    for nhw_r in range(1, 60):
        azz = AZZ_CLIPS * azz_r
        nhw = NHW_CLIPS * nhw_r
        nhi = TETEL_NHI
        total = azz + nhi + nhw
        shares = {"azz": azz / total, "nhi": nhi / total, "nhw": nhw / total}
        err = sum((shares[v] - TARGET[v]) ** 2 for v in TARGET)
        candidates.append((err, azz_r, nhw_r, shares, total))
candidates.sort(key=lambda c: c[0])
for err, azz_r, nhw_r, shares, total in candidates[:8]:
    print(f"  azz_r={azz_r:2d} nhw_r={nhw_r:2d}  "
          f"azz={shares['azz']:.3f} nhi={shares['nhi']:.3f} nhw={shares['nhw']:.3f}  "
          f"total={total}  err={err:.5f}")
