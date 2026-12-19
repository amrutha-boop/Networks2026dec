# README — Task 8: Clone Architecture Comparison

## What this task tested

Task 8 asked whether a clone model's *architecture* — not just its overall
fidelity — affects how well adversarial perturbations transfer from the
clone to the real victim firewall. Four architectures were compared:

- **MLP** (existing, from the original 20-seed experiment, seed 2222 at 91.6% fidelity)
- **Random Forest** (tree-based)
- **Gradient Boosting / XGBoost** (tree-based)
- **SVM (RBF kernel)** (linear/kernel-based)

## Controlled setup

To isolate the effect of architecture alone, all four models were trained
on the **identical 6,000-row dataset**:
- the same 4,000-row split of `attacker_scouted_data.csv` (seed 2222)
- plus the same 1,000 entropy-selected, firewall-labelled rows the MLP
  originally used (`entropy_queries_seed_2222.csv`)

All four were then:
- evaluated on the same held-out 1,000-row test set (Clone Fidelity)
- run through the identical 1,000-sample mutation loop (same features,
  same step sizes, same candidate logs) to measure Clone-Side Evasion
- had their successful mutations sent to the same live victim firewall to
  measure Transfer ESR

## Results

| Model | Clone Fidelity | Clone-Side Evasion | Transfer ESR |
|---|---|---|---|
| MLP | 91.6% | 100.0% | 13.80% |
| RandomForest | 98.8% | 46.2% | 51.30% |
| GradientBoosting (XGBoost) | 98.9% | 51.6% | **66.28%** |
| SVM (RBF) | 83.6% | 100.0% | 3.80% |

## Key findings

1. **Tree-based clones transfer far better than the MLP.** RandomForest
   and XGBoost reach 51.3% and 66.3% Transfer ESR respectively — roughly
   4–5x the MLP's 13.8% — despite flipping fewer of their own predictions
   (46–52% clone-side evasion vs. the MLP's 100%).

2. **Feature-importance alignment appears to explain this.** Both tree
   clones independently rank `Total Length of Bwd Packets` as the #1 most
   important feature, exactly matching the victim firewall's own ranking:

   | Model | Importance of `Total Length of Bwd Packets` | Rank |
   |---|---|---|
   | Victim firewall | 0.2332 | #1 of 8 |
   | RandomForest | 0.2659 | #1 of 8 |
   | GradientBoosting (XGBoost) | 0.2730 | #1 of 8 |

   This supports the hypothesis that when a surrogate's internal decision
   structure mirrors the victim's, perturbations found against the
   surrogate are more likely to actually cross the victim's real decision
   boundaries — not just the surrogate's.

3. **XGBoost is the best-performing surrogate overall** — highest fidelity
   (98.9%) and the highest Transfer ESR (66.28%) of all four models
   tested, and the highest weight on the shared top feature (0.273).

4. **SVM is the clear counterexample.** Despite matching the MLP's 100%
   clone-side evasion, it transfers the worst of all four (3.80%). It has
   no feature-importance structure at all to align with the victim, and
   also has the lowest fidelity (83.6%) of the four — consistent with the
   "rigid geometric boundary" hypothesis in the original task brief.

5. **Clone-side evasion rate is not a reliable predictor of real-world
   transferability — if anything, the relationship runs in the opposite
   direction here.** The two models that most easily fooled *themselves*
   (MLP, SVM — both 100%) transferred *worst* to the real firewall; the
   two models hardest to fool themselves (RandomForest, XGBoost)
   transferred *best*. Architectural similarity to the victim matters far
   more than how easily the surrogate itself can be perturbed.

## Files produced by this run

- `task8_architecture_comparison_results.csv` — the full results table
- `task8_transfer_esr_comparison.png` — bar chart of Transfer ESR by model

---

## Email sent to report these results

**Subject:** Task 8 Results: Clone Architecture Comparison (Tree vs. Kernel vs. MLP)

Hi Sir,

Here are the results for Task 8 -- comparing four clone architectures (MLP, RandomForest, Gradient Boosting/XGBoost, SVM) while holding the training data fixed, to isolate the effect of model architecture on evasion transferability.

**SETUP**
All four clones were trained on the IDENTICAL 6,000-row dataset: the same 4,000-row split of the original 5,000-query data (seed 2222) plus the same 1,000 entropy-selected, firewall-labelled queries used for the original MLP clone. All four were evaluated on the same held-out 1,000-row test set, and all four were run through the same 1,000-sample mutation loop against the same live victim firewall.

**RESULTS**

| Model | Clone Fidelity | Clone-Side Evasion | Transfer ESR |
|---|---|---|---|
| MLP | 91.6% | 100.0% | 13.80% |
| RandomForest | 98.8% | 46.2% | 51.30% |
| GradientBoosting (XGBoost) | 98.9% | 51.6% | 66.28% |
| SVM (RBF) | 83.6% | 100.0% | 3.80% |

**KEY FINDINGS**

1. Tree-based clones transfer far better than the MLP. RandomForest and XGBoost achieve 51.3% and 66.3% transfer ESR respectively, roughly 4-5x the MLP's 13.8%, despite flipping fewer of their own predictions (46-52% clone-side evasion vs. the MLP's 100%).

2. Feature importance alignment appears to explain this. Both tree clones independently rank "Total Length of Bwd Packets" as the #1 most important feature, exactly matching the victim firewall's own ranking (victim importance: 0.233; RandomForest: 0.266; XGBoost: 0.273). This supports the hypothesis that when a surrogate's internal decision structure mirrors the victim's, adversarial perturbations found against the surrogate are more likely to cross the victim's actual decision boundaries.

3. XGBoost is the best-performing surrogate overall -- highest fidelity (98.9%) and the highest transfer ESR (66.28%) of all four models tested.

4. SVM confirms the opposite case. Despite matching the MLP's 100% clone-side evasion, SVM transfers the worst of all four (3.80%). It has no feature-importance structure to align with the victim at all, and also has the lowest fidelity (83.6%) of the four.

5. Clone-side evasion rate is not a reliable predictor of real-world transferability -- if anything, the relationship here runs in the opposite direction. The two models that most easily fooled themselves (MLP, SVM, both 100%) transferred worst to the real firewall; the two models that were hardest to fool themselves (RandomForest, XGBoost) transferred best. Architectural similarity to the victim appears to matter far more than how easily the surrogate itself can be fooled.

Full results table and the comparison chart are attached/available on request.

Best,
[Your name]
