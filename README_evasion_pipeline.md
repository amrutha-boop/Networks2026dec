# README — Task 5/7 Entropy-Clone Evasion Pipeline

## What was run, in order

1. **`network_defender7.py`** (1st pass) — trained the victim `RandomForestClassifier`
   on the full CIC-IDS2017 dataset (99.59% accuracy), generated the 5,000-row
   `attacker_scouted_data.csv`, ran the Task 7 offline evaluation, then crashed
   as expected at the start of the evasion section (no checkpoints existed yet).

2. **`task5_20seeds_SAVE_MODELS.py`** — read `attacker_scouted_data.csv`, ran
   the full 20-seed entropy-based active learning loop, and this time correctly
   saved a checkpoint + scaler for **every** seed and printed "RESULT FOR THIS
   SEED" 20 times (confirming the earlier indentation bug is fixed).

3. **`network_defender7.py`** (2nd pass) — reran Tasks 1/2/7 identically, then
   continued past the evasion section this time: extracted true-positive,
   non-PortScan logs, mutated them against the 91.6%-fidelity clone, sent the
   results to the real firewall, and produced ESR + the Feature Sensitivity
   Graph.

## Key results

**Task 5 (20-seed clone training)**
- Baseline clone mean fidelity: 90.05% (95% CI: 89.59–90.51%)
- Entropy-improved clone mean fidelity: 90.59% (95% CI: 89.99–91.19%)
- Mean improvement: +0.54 pp, **not statistically significant** (p = 0.112)
- Seed **2222** was selected as the "91.6% clone" (exact match: 91.60%)

**Task 7 (offline replay on attacker_scouted_data.csv)**
- Experimental ESR (random-noise attacker data): 84.88% classified benign
- Stored/fresh agreement: 100% (firewall is deterministic, as expected)
- Minimum observed delta: 0.00000812

**Evasion test (true pipeline deliverable)**
- Extracted 1,000 true-positive, non-PortScan logs (78,659 were eligible)
- **Clone-side evasion: 1000/1000 (100%)** — every row was mutated to flip
  the clone to benign
- **ESR against the real victim firewall: 13.80%** (138 / 1000)
- Feature Sensitivity Graph (mean normalized δ among rows where that
  feature won):

  | Feature | Mean δ |
  |---|---|
  | Flow Duration | 0.0200 |
  | Flow Packets/s | 0.0200 |
  | Total Length of Fwd Packets | 0.0219 |
  | Flow Bytes/s | 0.0437 |
  | Total Length of Bwd Packets | never won (NaN) |

## Is this right?

Mechanically, yes — the pipeline ran correctly end to end and every number is
internally consistent (ESR formula, extraction filters, checkpoint selection
all match spec). But two results need a second look before you report them
as final:

### 1. The δ values are hitting a measurement floor, not a true minimum
`Flow Duration` and `Flow Packets/s` both landed at *exactly* 0.0200 — which
is your `STEP_FRACTION`, the very first increment tried. That's not a
coincidence: it means for most winning rows, the **first step already flipped
the clone**, so you never actually measured how small a change could have
worked — you only know "0.02 was sufficient," not "0.02 was necessary." The
true minimum could be much smaller. This makes the FSG ranking between these
two features unreliable (they're tied at the floor, not genuinely tied in
difficulty). To fix: start with a much smaller `STEP_FRACTION` (e.g. 0.001)
and/or follow up a successful flip with a binary search between the last
failing value and the first flipping value to pin down the real threshold.

### 2. 100% clone evasion vs. 13.8% real evasion is a real, meaningful gap
This isn't a bug — it's a legitimate and interesting finding: adversarial
perturbations crafted against the MLP clone almost never transfer to the
real `RandomForestClassifier`. This is expected when attacking a *different
model family* (neural net vs. tree ensemble) — their decision boundaries can
diverge sharply even when the clone has reasonably high overall fidelity
(91.6%). Fidelity measures *average* agreement across typical inputs, not
agreement specifically in the adversarial direction you're searching. Worth
stating explicitly in your writeup: fidelity ≠ transferability.

### 3. `Total Length of Bwd Packets` never wins — worth investigating separately
It's the single most important feature for the *real* firewall
(importance 0.233, the highest of all 8), but it never had the smallest δ in
your per-row contest. That could mean it's genuinely harder to flip via this
feature against the clone, or it could mean other features in your mutation
order simply reach a flip first and the search stops trying it (your current
code tries every feature in the list every time, so it should have had a
chance — but it's worth confirming it ever flips **at all**, separately from
whether it ever "wins").

## Would a different feature work better?

Given the 13.8% transfer rate, this is the right question to ask. Two angles:

- **If the goal is fooling the clone cheaply**: `Flow Duration` and
  `Flow Packets/s` currently look "cheapest," but per point 1 above, that's
  an artifact of your step size — rerun with a finer step before trusting
  this ranking.
- **If the goal is fooling the real firewall (raising that 13.8% ESR)**:
  the feature importances from your own `model.feature_importances_` output
  suggest `Total Length of Bwd Packets` (0.233) and `Destination Port`
  (0.183) are what the *real* firewall leans on most. Since your clone
  doesn't perfectly mirror the real boundary, deliberately pushing on the
  features the real model weights heaviest — even if they're not the
  "cheapest" against the clone — may produce adversarial examples that
  transfer better. A useful follow-up experiment: force the mutation search
  to use **only** `Total Length of Bwd Packets` and compare the resulting
  ESR against the 13.80% you have now. That directly tests whether
  targeting the real model's top feature beats optimizing purely against
  the clone's (possibly misleading) boundary.
