# Task 6B – Drift Test: Unseen PortScan Attack

## 1. Objective

The objective of Task 6B was to evaluate how well the cloned models generalise to a completely unseen network attack class.

PortScan was selected as the unseen attack class. The original firewall was trained using all attack types, including PortScan, whereas both clone models were trained using only non-PortScan samples.

The experiment compares:
- **Baseline Clone:** Trained using 4,000 firewall-labelled samples.
- **Entropy-Based Clone:** Trained using the same 4,000 initial samples plus 1,000 additional samples selected through entropy-based uncertainty sampling.

Both clones were evaluated on the same held-out PortScan test set.

## 2. Dataset Preparation

The CIC-IDS2017 dataset was loaded from `MachineLearningCSV/*.csv`.

Eight features were used:
1. Destination Port
2. Flow Duration
3. Total Fwd Packets
4. Total Backward Packets
5. Total Length of Fwd Packets
6. Total Length of Bwd Packets
7. Flow Bytes/s
8. Flow Packets/s

Data cleaning included:
- Removing whitespace from column names.
- Converting feature columns to numeric values.
- Replacing infinite values with missing values.
- Removing rows containing missing or invalid feature values.
- Normalising attack labels to identify PortScan records.

**Dataset statistics:**
- Raw records: 2,830,743
- Cleaned records: 2,827,876
- Records removed: 2,867

## 3. Firewall Training and Test Set

A Random Forest firewall was trained using all attack classes, including PortScan.

The dataset was divided into:
- 80% firewall training partition: 2,262,300 records.
- 20% firewall held-out partition: 565,576 records.

The PortScan records in the firewall's training partition were 127,047.

The PortScan test set was extracted only from the firewall's held-out partition.

**PortScan test set:**
- Total records: 31,757
- Firewall predicted Malicious: 31,633
- Firewall predicted Benign: 124
- Firewall agreement with the true PortScan attack label: 99.61%

This ensures that PortScan was known to the original firewall but excluded from the clone training and candidate data.

## 4. Clone Training Methodology

### Baseline Clone

- Used 5,000 firewall-labelled non-PortScan query samples.
- Split into 4,000 training samples and 1,000 internal holdout samples.
- Trained a PyTorch Multi-Layer Perceptron (MLP).

### Entropy-Based Clone

- Used the same initial 4,000 training samples.
- Evaluated a fixed pool of 20,000 non-PortScan candidate samples.
- Calculated Shannon entropy from the baseline clone's predicted probabilities.
- Selected the 1,000 samples with the highest entropy.
- Queried the firewall for their labels.
- Added these samples to the original training set.

Final training size: 5,000 samples.

### Model Configuration

- Architecture: 8 → 32 → 16 → 1
- Activation: ReLU
- Loss function: Binary Cross-Entropy with Logits
- Optimiser: Adam
- Learning rate: 0.001
- Epochs: 100
- Batch size: 32
- Seeds: 20

The same fixed query and candidate source rows were shared across all seeds. The train/holdout split and model initialisation varied by seed.

## 5. Evaluation Metrics

Both clones were evaluated against the original firewall's predictions on the same PortScan test set.

The metrics were:
- **Malicious Precision:** How many of the clone's malicious predictions agreed with the firewall.
- **Malicious Recall-Fidelity:** How many of the firewall's malicious predictions were reproduced by the clone.
- **Malicious F1:** Harmonic mean of malicious precision and recall-fidelity.
- **Overall Fidelity:** Percentage of all predictions matching the firewall.

These are clone-to-firewall fidelity measurements, not independent real-world attack-detection accuracy.

## 6. Results

The following results are averaged across 20 seeds.

| Metric | Baseline Mean (SD) | Entropy Mean (SD) |
|---|---:|---:|
| Malicious Precision | 96.91% (3.33%) | 97.12% (3.82%) |
| Malicious Recall-Fidelity | 0.05% (0.01%) | 0.07% (0.06%) |
| Malicious F1 | 0.10% (0.03%) | 0.13% (0.12%) |
| Overall Fidelity | 0.44% (0.01%) | 0.46% (0.06%) |

### Paired Statistical Comparison

Difference is calculated as Entropy minus Baseline, in percentage points.

| Metric | Difference (pp) | 95% CI (pp) | p-value |
|---|---:|---:|---:|
| Malicious Precision | +0.210 | [-1.798, +2.219] | 0.8288 |
| Malicious Recall-Fidelity | +0.018 | [-0.010, +0.047] | 0.1859 |
| Malicious F1 | +0.037 | [-0.019, +0.093] | 0.1861 |
| Overall Fidelity | +0.018 | [-0.010, +0.046] | 0.1856 |

All four metrics had p-values greater than 0.05, and all paired 95% confidence intervals included zero.

Therefore, none of the improvements from entropy sampling were statistically significant.

## 7. Interpretation and Conclusion

The entropy-based clone achieved slightly higher average values across all four metrics. However, these improvements were not statistically significant.

Both clones demonstrated very poor generalisation to the unseen PortScan attack class, particularly in malicious recall-fidelity and overall fidelity.

Although malicious precision was high, it should not be interpreted in isolation. The clones reproduced very few of the firewall's malicious predictions, as reflected by their extremely low recall-fidelity.

**Final conclusion:** The experiment did not demonstrate successful generalisation to the unseen PortScan class. Entropy-based sampling did not provide a statistically significant improvement over the baseline clone.

## 8. Limitations

- Only one unseen attack class, PortScan, was evaluated.
- The experiment used eight selected network-flow features.
- All 20 seeds shared the same firewall and PortScan test pool.
- Confidence intervals and p-values therefore represent seed-to-seed variation, not variation across independent datasets.
- Fidelity measures agreement with the original firewall, not actual real-world detection performance.

## 9. Output Files

The script saves the following files in `task6B_drift_outputs/`:

| File | Description |
|---|---|
| `task6B_portscan_drift_test_pool.csv` | Fixed PortScan test records and firewall predictions |
| `task6B_portscan_per_seed_results.csv` | Per-seed metrics and confusion counts |
| `task6B_portscan_statistical_summary.csv` | Mean results, confidence intervals and paired statistical tests |
| `task6B_source_row_provenance.csv` | Source row indices and query/candidate roles |
| `README_task6B_results.md` | Automatically generated results summary |

## 10. Overall Outcome

Task 6B tested whether a clone trained without PortScan examples could reproduce the firewall's decisions on that unseen attack class.

The results showed that both clones struggled to generalise. Entropy sampling produced small numerical improvements, but the differences were not statistically significant.

This highlights the difficulty of reproducing a model's behaviour when evaluated on an attack class that was excluded from the clone's training data.