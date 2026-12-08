### Task 5 – Entropy-Based Active Learning

The objective of Task 5 was to investigate whether the clone could improve its fidelity by selecting additional training samples based on its own prediction uncertainty.

The experiment began with the existing 5,000-query dataset. A baseline PyTorch clone was trained and evaluated. A pool of 20,000 unlabeled network-flow samples was then created. The clone predicted the malicious probability for each sample, and Shannon entropy was calculated to measure prediction uncertainty.

The 1,000 samples with the highest entropy were selected and queried against the black-box firewall to obtain their true labels. These 1,000 newly labelled samples were added to the original 5,000 training samples, producing an augmented dataset of 6,000 samples. The clone was retrained and evaluated on the same held-out test split used for the baseline.

The experiment was repeated across 20 random seeds.

**Results:**

- Baseline mean fidelity (5,000 queries): 90.265%.
- Entropy-improved mean fidelity (6,000 total training samples): 91.625%.
- Mean improvement: +1.360 percentage points.
- Paired improvement 95% confidence interval: [+0.842, +1.878] percentage points.
- Paired t-test p-value: 0.000027.

The paired t-test produced a statistically significant result at the 0.05 significance level. The confidence interval for the paired improvement also lies entirely above zero.

These findings provide evidence that selecting additional samples using Shannon entropy improved the clone's average fidelity in this experiment. The results suggest that uncertainty-based active learning can help the clone learn from informative samples rather than relying exclusively on random queries.