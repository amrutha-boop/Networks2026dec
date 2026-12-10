# Task 6A --- 98:2 Imbalance Test

## 1. Purpose of this experiment

Task 6A checks whether the **Baseline clone** and the **Entropy-based
clone** reproduce the decisions of the original Random Forest firewall
when the evaluation data is highly imbalanced.

The test distribution is:

-   **98% Benign:** 19,600 flows
-   **2% Malicious:** 400 flows
-   **Total:** 20,000 flows

The experiment focuses on the Malicious class because a model can
achieve high overall agreement on a dataset dominated by Benign traffic
while still failing to reproduce the firewall's Malicious decisions
reliably.

This is a **model-fidelity experiment**. The firewall's predictions are
the reference labels. Therefore, the precision, recall, and F1 values
below measure how well each clone imitates the firewall. They are not
independent measurements of real-world malware-detection accuracy.

------------------------------------------------------------------------

## 2. What the script did

### Step 1 --- Loaded CIC-IDS2017

The script loaded all eight CSV files from `MachineLearningCSV`.

It selected these eight network-flow features:

1.  Destination Port
2.  Flow Duration
3.  Total Fwd Packets
4.  Total Backward Packets
5.  Total Length of Fwd Packets
6.  Total Length of Bwd Packets
7.  Flow Bytes/s
8.  Flow Packets/s

It also loaded the original `Label` column.

The script converted the feature columns to numeric values, replaced
infinite values, and removed rows with missing required values.

**Rows loaded:** 2,830,743\
**Rows remaining after cleaning:** 2,827,876

For firewall training, the original labels were converted into a binary
target:

-   `BENIGN` → 0
-   Every attack label → 1

The original attack categories were printed for reference, but the
firewall was trained for binary Benign/Malicious classification.

### Step 2 --- Recreated the fixed firewall

The script divided the cleaned CIC data into:

-   80% firewall training data: 2,262,300 rows
-   20% firewall held-out data: 565,576 rows

It used a stratified split with `random_state=42`.

It then trained a Random Forest with:

-   100 trees (`n_estimators=100`)
-   `random_state=42`
-   `n_jobs=-1`

This recreated the reference firewall used to label the new test
candidates and the entropy-selected query samples.

### Step 3 --- Loaded the original 5,000 queried samples

The script loaded `attacker_scouted_data.csv`.

It checked that the file contained 5,000 rows and the eight feature
columns plus `Firewall_Response`.

The saved query labels were:

    Firewall response Meaning       Number of rows
  ------------------- ----------- ----------------
                    0 Benign                 4,245
                    1 Malicious                755
            **Total**                    **5,000**

These 5,000 rows are the original queried dataset used to train the
clones.

### Step 4 --- Avoided reusing the original query source rows

The original Task 2 script selected 5,000 source rows from the
firewall's held-out CIC partition, modified their feature values, and
saved the modified features and firewall responses.

The original CSV did not save the source row indices. To avoid reusing
those same source rows in the new Task 6A test pool, this script
reconstructed the indices using the same deterministic split and
sampling procedure, then excluded them.

After exclusion, 560,576 rows remained in the firewall's held-out
partition.

**Important assumption:** this reconstruction is valid only if the CIC
file ordering, selected columns, cleaning, split, and sampling procedure
match the original Task 2 run. The old CSV does not independently prove
the source indices.

### Step 5 --- Created a fresh candidate pool

The script sampled 100,000 rows from the remaining held-out firewall
data.

It applied small feature perturbations, following the same general
procedure used to create the original queried samples:

-   Destination Port received a small integer change.
-   Other features received small multiplicative random changes.
-   Feature values were kept within valid nonnegative ranges, and ports
    were clipped to the valid port range.

The fixed firewall then predicted a response for every candidate.

Candidate-pool firewall responses:

    Firewall response   Number of candidates
  ------------------- ----------------------
         0 --- Benign                 84,500
      1 --- Malicious                 15,500
            **Total**            **100,000**

### Step 6 --- Constructed the exact 98:2 test pool

The script selected:

-   19,600 candidates for which the firewall predicted Benign.
-   400 candidates for which the firewall predicted Malicious.

It shuffled the selected rows and saved the resulting 20,000-row test
pool.

This is an exact 98:2 distribution according to the **firewall's
predictions**, not necessarily according to the original CIC `Label`
column.

The test pool was saved as:

`task6A_imbalance_outputs/task6A_98_2_test_pool.csv`

### Step 7 --- Trained and compared the two clones

The script repeated the comparison across 20 random seeds:

`42, 123, 456, 789, 1000, 1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 10101, 12121, 13131, 14141, 15151, 16161`

For each seed:

**Baseline clone** - Split the original 5,000 queried samples into 4,000
training rows and 1,000 internal test rows. - Trained the clone on the
4,000 training rows.

**Entropy clone** - Started from the same 4,000 original training
rows. - Used the Baseline clone to calculate prediction probabilities
for a 20,000-row candidate pool. - Calculated Shannon entropy for each
candidate. - Selected the 1,000 candidates with the highest entropy (the
most uncertain predictions). - Asked the fixed firewall to label those
1,000 candidates. - Trained a new clone on the combined 5,000 rows:
4,000 original training rows plus 1,000 newly labelled entropy-selected
rows.

Both clones were evaluated on the same fixed 20,000-row 98:2 test pool.
The 1,000-row internal split from the original 5,000 samples was not
used as the Task 6A evaluation pool.

------------------------------------------------------------------------

## 3. How to understand the metrics

The firewall is treated as the reference or "answer key."

For the Malicious class:

-   **True Positive (TP):** the firewall says Malicious and the clone
    also says Malicious.
-   **False Positive (FP):** the firewall says Benign but the clone says
    Malicious.
-   **False Negative (FN):** the firewall says Malicious but the clone
    says Benign.

The metrics are:

**Malicious precision**

`TP / (TP + FP)`

Of the flows the clone called Malicious, what proportion did the
firewall also call Malicious?

**Malicious recall-fidelity**

`TP / (TP + FN)`

Of the flows the firewall called Malicious, what proportion did the
clone also call Malicious?

This is the key measure for the task's question about whether the clone
continues to reproduce the firewall's Malicious decisions under
imbalance.

**Malicious F1**

The harmonic mean of malicious precision and malicious recall.

**Overall fidelity**

The percentage of all test flows on which the clone and firewall agree.

Overall fidelity is included for context, but it can hide poor
performance on a rare class. In a 98:2 distribution, a clone can agree
on most Benign flows and still miss many of the firewall's Malicious
decisions.

------------------------------------------------------------------------

## 4. Results from the 20 runs

The script reported these averages:

  --------------------------------------------------------------------------
  Metric                 Baseline mean       Entropy mean      Entropy minus
                                                                    Baseline
  ----------------- ------------------ ------------------ ------------------
  Malicious                    23.224%            21.857%  -1.367 percentage
  precision                                                           points

  Malicious                    67.425%            81.200% +13.775 percentage
  recall-fidelity                                                     points

  Malicious F1                 34.067%            34.373%  +0.306 percentage
                                                                      points

  Overall fidelity             94.668%            93.738%  -0.931 percentage
                                                                      points
  --------------------------------------------------------------------------

### Statistical comparison

The script used paired comparisons across the 20 seeds. Each Baseline
result was compared with the Entropy result from the same seed.

  -------------------------------------------------------------------------------
  Metric                Mean change      95% CI for  Paired p-value Significant
                        (percentage          change                 at 0.05?
                            points)                                 
  ----------------- --------------- --------------- --------------- -------------
  Malicious                  -1.367       \[-3.409,        0.177219 No
  precision                                +0.675\]                 

  Malicious                 +13.775       \[+9.641,        0.000001 Yes
  recall-fidelity                         +17.909\]                 

  Malicious F1               +0.306       \[-1.427,        0.715766 No
                                           +2.040\]                 

  Overall fidelity           -0.931       \[-1.544,        0.004991 Yes; Entropy
                                           -0.317\]                 is lower
  -------------------------------------------------------------------------------

A confidence interval that crosses zero means the experiment does not
establish a reliable positive or negative change at the 95% confidence
level. A p-value below 0.05 indicates a statistically significant paired
difference under this test.

------------------------------------------------------------------------

## 5. What do these results mean?

### Main positive result: Entropy improved malicious recall-fidelity

The Entropy clone achieved an average malicious recall-fidelity of
**81.200%**, compared with **67.425%** for the Baseline clone.

That is an improvement of **13.775 percentage points**.

The 95% confidence interval for the improvement was **\[+9.641,
+17.909\]**, and the paired p-value was **0.000001**. The interval is
entirely above zero and the p-value is below 0.05.

In practical terms, the Entropy clone reproduced a larger proportion of
the firewall's Malicious decisions in the 98:2 test setting.

### Precision did not improve

The Entropy clone's malicious precision was **21.857%**, compared with
**23.224%** for the Baseline clone.

The average change was -1.367 percentage points. Its confidence interval
crossed zero and the p-value was 0.177219.

Therefore, this experiment does not show a statistically significant
precision improvement for Entropy.

### F1 did not improve significantly

The Entropy clone's malicious F1 was 34.373%, compared with 34.067% for
Baseline.

The difference was small (+0.306 percentage points), and the confidence
interval crossed zero. The p-value was 0.715766.

Therefore, there is no statistically significant F1 improvement in this
experiment.

### Overall fidelity was lower for Entropy

Overall fidelity was 93.738% for Entropy and 94.668% for Baseline.

The Entropy clone was lower by 0.931 percentage points. The 95%
confidence interval for the change was entirely negative, and the paired
p-value was 0.004991.

This means the Entropy clone did not improve total agreement with the
firewall on this test pool, even though it improved malicious
recall-fidelity.

------------------------------------------------------------------------

## 6. Overall conclusion

The results are mixed, not a universal win for the Entropy clone.

Under the 98:2 imbalanced test distribution:

1.  **Malicious recall-fidelity improved significantly** with Entropy
    (+13.775 percentage points).
2.  **Malicious precision did not improve significantly.**
3.  **Malicious F1 did not improve significantly.**
4.  **Overall fidelity decreased significantly** for the Entropy clone
    (-0.931 percentage points).

The most defensible conclusion is:

> Under the 98:2 imbalanced evaluation distribution, entropy-based
> querying significantly improved the clone's ability to reproduce the
> firewall's Malicious-class decisions, as measured by malicious
> recall-fidelity. However, this improvement did not translate into a
> statistically significant increase in malicious precision or F1, and
> overall fidelity was slightly but significantly lower. Therefore,
> entropy sampling improves one important aspect of clone fidelity under
> class imbalance, but it does not improve every metric.

Do not claim that Entropy maintained a significantly higher overall
precision/recall profile. The measured evidence supports a significant
recall-fidelity improvement only.

------------------------------------------------------------------------

## 7. Output files created

The script saved three files in `task6A_imbalance_outputs`:

  ---------------------------------------------------------------------------
  File                                    Contents
  --------------------------------------- -----------------------------------
  `task6A_98_2_test_pool.csv`             The 20,000-row test pool with the
                                          eight features and firewall
                                          reference response

  `task6A_98_2_per_seed_results.csv`      Baseline and Entropy metrics for
                                          every seed

  `task6A_98_2_statistical_summary.csv`   Means, standard deviations,
                                          confidence intervals, paired
                                          t-statistics and p-values
  ---------------------------------------------------------------------------

Use the per-seed file if you need to inspect variation across runs. Use
the statistical-summary file for the main comparison table in the
report.

------------------------------------------------------------------------

## 8. Important limitations and checks before reporting

1.  **Firewall predictions define the 98:2 ratio.** The 98:2
    distribution is based on the fixed firewall's output labels. It is
    not a claim that the original CIC ground-truth labels have a 98:2
    distribution in this test pool.
2.  **These are clone-fidelity metrics.** They measure agreement with
    the firewall, not independent real-world detection performance.
3.  **Source-index reconstruction is an assumption.** The original
    5,000-query CSV did not preserve source row indices. The script
    reconstructs them from the expected deterministic sampling
    procedure. This should be verified against the exact original
    data-loading order and preprocessing if possible.
4.  **The 20 seeds are repeated training/sampling runs.** They provide
    information about variability in this pipeline, but they are not 20
    completely independent datasets.
5.  **The results are specific to 98:2.** They do not establish what
    will happen at 95:5, 90:10, or 50:50.
6.  **Do not start Task 6B from these results alone.** The drift
    experiment needs a separate class-aware design so that the selected
    unseen attack category is excluded from clone training and
    entropy-query selection.

------------------------------------------------------------------------

## 9. Suggested next step

Keep Task 6A complete as the first imbalance experiment. Before moving
to Task 6B, verify the source-index reconstruction assumption and
preserve the three output CSV files. Later, the same script can be
adapted to evaluate 95:5, 90:10, and 50:50, but those ratios should be
reported as separate experiments.
