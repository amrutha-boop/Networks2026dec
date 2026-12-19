# Network Defender: Black-Box Model Extraction, Active Learning and Transferability Evaluation

**Research Project | Network Security | Machine Learning | PyTorch**

## 1. Project Overview

This project investigates the development and evaluation of a machine-learning-based network intrusion detection system and the extent to which its decision-making behaviour can be reproduced by substitute models.

The project uses the CIC-IDS2017 dataset to train a Random Forest-based network traffic classifier, which serves as the original victim model.

A substitute neural network is then trained using input-output queries to the original classifier. Different learning strategies are investigated to improve the substitute's fidelity, including Jacobian-based sampling, decision-boundary proximity, KL divergence and entropy-based active learning.

The project further evaluates the substitute models under class imbalance, unseen attack-category drift and controlled offline feature-mutation experiments.

The primary focus is on **model fidelity, generalisation, experimental reliability and cross-architecture transferability**.

## 2. Project Objectives

- Develop a machine-learning-based network traffic classifier.
- Investigate black-box model extraction using input-output queries.
- Implement a PyTorch Multi-Layer Perceptron (MLP) as a substitute model.
- Investigate Jacobian sensitivity and decision-boundary-based sample selection.
- Explore KL-divergence-based training and probability information.
- Implement entropy-based active learning.
- Compare baseline and improved substitute models.
- Evaluate model fidelity under class imbalance.
- Investigate generalisation to an unseen attack category.
- Conduct offline feature-sensitivity and cross-architecture transferability experiments.
- Identify limitations and reliability issues in substitute-model evaluation.

## 3. Dataset

**Dataset:** CIC-IDS2017

The dataset contains benign network traffic and multiple categories of malicious traffic, including:

- DoS Hulk
- DDoS
- PortScan
- DoS GoldenEye
- FTP-Patator
- SSH-Patator
- Slowloris
- Slowhttptest
- Bot
- Web Attacks
- Infiltration

The original classifier uses a binary classification setup:

| Label | Meaning |
|---|---|
| 0 | Benign |
| 1 | Malicious |

### Selected input features

The final eight-feature classifier uses:

1. Destination Port
2. Flow Duration
3. Total Fwd Packets
4. Total Backward Packets
5. Total Length of Fwd Packets
6. Total Length of Bwd Packets
7. Flow Bytes/s
8. Flow Packets/s

Feature-selection experiments were also conducted using the wider feature set of up to 78 input features.

## 4. System Architecture

The project consists of three main components.

### A. Original Network Defender

A Random Forest classifier trained on CIC-IDS2017.

- Eight selected input features.
- Binary classification.
- Approximately 99.6% observed classification accuracy.

### B. Substitute Model

A PyTorch Multi-Layer Perceptron trained using predictions obtained from the original classifier.

Architecture:

`8 → 32 → 16 → 1`

- Input layer: 8 features
- Hidden layer 1: 32 neurons
- Hidden layer 2: 16 neurons
- Output layer: 1 neuron
- Activation: ReLU
- Loss: Binary Cross Entropy
- Optimizer: Adam

### C. Evaluation Framework

The original classifier and substitute models are compared using fidelity metrics, statistical comparisons, class-specific evaluation and offline transferability experiments.

## 5. Experimental Tasks

### Task 1 — Original Network Defender and Feature Selection

Developed the original Random Forest classifier using CIC-IDS2017.

Investigated feature importance and compared different feature-subset sizes and classification algorithms.

Representative results:

| Number of features | Accuracy |
|---|---:|
| 10 | 99.58% |
| 30 | 99.82% |
| 70 | 99.80% |
| 78 | 99.78% |

The eight-feature implementation achieved approximately 99.6% accuracy and was retained as the compact original classifier.

### Task 2 — Black-Box Probing

Queried the original classifier using 5,000 network-flow samples.

The resulting input-output dataset was saved as:

`attacker_scouted_data.csv`

This dataset provided the initial labelled query data for substitute-model training.

Recorded responses:

- Benign: 4,244
- Malicious: 756

### Tasks 3–4 — Substitute Training and Query Selection

Implemented a PyTorch MLP to approximate the original classifier.

Investigated:
- Random query selection.
- Jacobian-based sensitivity.
- Decision-boundary proximity.
- KL-divergence-based probability information.
- Combined weighted selection strategies.

The experimentally selected combination was:

| Component | Weight |
|---|---:|
| Jacobian | 0.6 |
| Boundary | 0.3 |
| KL divergence | 0.1 |

The reported mean validation improvement was +0.975 percentage points. However, the 95% confidence interval crossed zero, so the improvement was not statistically established.

### Task 5 — Entropy-Based Active Learning

Investigated whether the substitute model could identify uncertain samples and use them to improve its fidelity.

Method:
1. Train a baseline MLP.
2. Construct an unlabelled candidate pool of 20,000 traffic samples.
3. Calculate Shannon entropy from the substitute model's predictions.
4. Select the 1,000 most uncertain samples.
5. Query the original classifier for their labels.
6. Retrain the substitute model.
7. Compare both models on the same held-out evaluation samples.

Two separate 20-seed runs were documented:

| Metric | Earlier run | Later run |
|---|---:|---:|
| Baseline fidelity | 90.265% | 90.05% |
| Entropy fidelity | 91.625% | 90.59% |
| Improvement | +1.360 pp | +0.54 pp |
| p-value | 0.000027 | 0.112 |

The earlier run showed a statistically significant improvement. The later run did not.

This discrepancy is retained as an experimental reproducibility consideration rather than treating the earlier result as the definitive outcome.

### Task 6A — Class Imbalance Evaluation

Investigated substitute-model fidelity under a 98:2 benign-to-malicious traffic distribution.

The evaluation compared baseline and entropy-based clones using:

- Malicious precision
- Malicious recall-fidelity
- Malicious F1
- Overall fidelity

The purpose was to investigate whether improvements in overall agreement translated into improved agreement on the minority malicious class.

### Task 6B — Unseen Attack Drift Evaluation

Investigated whether the substitute models could reproduce the original classifier's decisions on PortScan traffic excluded from substitute training.

Results across 20 seeds:

| Metric | Baseline Mean (SD) | Entropy Mean (SD) |
|---|---:|---:|
| Malicious Precision | 96.91% (3.33%) | 97.12% (3.82%) |
| Malicious Recall-Fidelity | 0.05% (0.01%) | 0.07% (0.06%) |
| Malicious F1 | 0.10% (0.03%) | 0.13% (0.12%) |
| Overall Fidelity | 0.44% (0.01%) | 0.46% (0.06%) |

The small numerical improvements from entropy sampling were not statistically significant.

The extremely low recall-fidelity demonstrated that neither substitute successfully reproduced the original classifier's malicious decisions on the unseen PortScan category.

### Task 7 — Offline Firewall Replay

Re-queried the original classifier using the saved probing dataset to examine prediction consistency.

- Stored-versus-fresh prediction agreement: 100%.
- Experimental baseline ESR under random-noise perturbation: 84.88%.

This provided a consistency check and baseline for the subsequent offline evaluation.

### Task 8 — Feature Mutation and Cross-Architecture Transferability

Investigated whether substitute-model architecture affected the transferability of offline feature-mutation outcomes to the original classifier.

Four substitute architectures were evaluated:

- Multi-Layer Perceptron
- Random Forest
- Gradient Boosting (XGBoost)
- Support Vector Machine (RBF)

The same 6,000-row training dataset was used to isolate architecture as the comparison variable.

Results:

| Architecture | Clone Fidelity | Clone-Side Evasion | Transfer ESR |
|---|---:|---:|---:|
| MLP | 91.6% | 100.0% | 13.80% |
| Random Forest | 98.8% | 46.2% | 51.30% |
| XGBoost | 98.9% | 51.6% | 66.28% |
| SVM (RBF) | 83.6% | 100.0% | 3.80% |

Key observations:

- Tree-based substitute models demonstrated higher transferability than the MLP and SVM in this experiment.
- Random Forest and XGBoost independently ranked Total Length of Backward Packets as their most important feature.
- The SVM achieved poor transferability despite a 100% clone-side result.
- Clone-side success did not reliably predict transfer to the original classifier.

**Measurement limitation:** The mutation step size imposed a lower bound on some reported modification distances. Consequently, the recorded values should not be interpreted as globally minimum perturbations.

## 6. Evaluation Metrics

The following metrics are used throughout the project.

| Metric | Purpose |
|---|---|
| Accuracy | Agreement with dataset ground-truth labels for the original classifier |
| Fidelity | Agreement between the substitute and original classifier |
| Precision | Proportion of positive predictions that are correct relative to the chosen reference labels |
| Recall-Fidelity | Proportion of original-model malicious predictions reproduced by the substitute |
| F1-score | Harmonic mean of precision and recall |
| Shannon Entropy | Measures uncertainty in predicted class probabilities |
| Jacobian Sensitivity | Measures local output sensitivity to input features |
| Confidence Interval | Quantifies uncertainty around an estimated mean |
| p-value | Used in statistical significance testing |
| Experimental ESR | Proportion of tested offline modification outcomes that also meet the specified success criterion on the original classifier |

## 7. Technologies Used

- Python
- PyTorch
- Scikit-learn
- Pandas
- NumPy
- SciPy
- Matplotlib
- XGBoost
- CIC-IDS2017

## 8. Repository Structure

The repository contains scripts and experimental outputs corresponding to the different project stages.

| File / Folder | Purpose |
|---|---|
| `MachineLearningCSV/` | CIC-IDS2017 dataset files, if locally available |
| `network_defender.py` | Original classifier implementation |
| `attacker_scouted_data.csv` | Black-box query dataset |
| `clone_model.py` | Baseline MLP substitute |
| `featureimp81.py` | Feature importance analysis |
| `test_feature_subsets.py` | Feature-subset evaluation |
| `rf_feature_selection.py` | Random Forest feature selection |
| `dt_feature_selection.py` | Decision Tree feature selection |
| `logistic_feature_selection.py` | Logistic Regression feature selection |
| `svm_feature_selection.py` | SVM feature selection |
| `task5_20seeds_SAVE_MODELS.py` | Entropy-based active-learning experiment |
| `task6breadme.txt` | Task 6B experimental notes |
| `kl/` | KL-based experimental scripts |
| `task5_20seed_outputs/` | Saved experimental model outputs, where available |

Refer to individual task scripts and experiment notes for implementation-specific details. Some historical and experimental files may be superseded or require additional data files.

## 9. Installation

Clone the repository:

```bash
git clone https://github.com/amrutha-boop/Networks2026dec.git
cd Networks2026dec
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The project uses Python and the following main packages:

```bash
pip install numpy pandas scipy scikit-learn matplotlib torch xgboost
```

## 10. Running the Experiments

The general experimental workflow is:

1. Prepare the CIC-IDS2017 dataset.
2. Train the original Network Defender.
3. Generate the black-box query dataset.
4. Train the baseline substitute model.
5. Execute the sample-selection experiments.
6. Run class-imbalance and unseen-attack evaluations.
7. Perform offline replay and architecture-comparison experiments.

Individual scripts may require saved models, scalers, CSV files or other intermediate outputs.

Check the relevant script and task documentation before running an experiment.

## 11. Limitations

This project has several important limitations:

- Experiments are primarily based on CIC-IDS2017 rather than live network traffic.
- Fidelity measures agreement with the original classifier, not independent real-world detection accuracy.
- The original classifier uses binary labels rather than distinguishing individual attack categories.
- Some entropy-based results differ across independent runs.
- The entropy and baseline experiments use different query budgets in the reported comparison.
- The unseen PortScan experiment demonstrates poor generalisation.
- Some model checkpoints and intermediate probability datasets are not included in the repository.
- The minimum modification distances are constrained by the experimental search step size.
- The reported transferability results are specific to the selected dataset, classifier and experimental configuration.

These limitations are important when interpreting the results and considering future improvements.

## 12. Future Work

Potential extensions include:

- Repeating experiments with controlled and equal query budgets.
- Improving reproducibility through saved checkpoints and configuration files.
- Investigating multiclass attack classification.
- Evaluating additional unseen attack categories.
- Testing under additional traffic-distribution shifts.
- Refining feature-sensitivity measurements.
- Improving modification-distance estimation.
- Investigating why tree-based substitute architectures transfer differently from neural networks.
- Evaluating the approach on additional datasets.

## 13. Research Scope and Responsible Use

This repository is intended for academic research and controlled experimentation with machine-learning classifiers.

All feature-mutation and transferability experiments are offline evaluations against the project's own locally implemented classifier.

The experiments do not establish that the same results apply to commercial firewalls, production networks or real-world security systems.

The project should be used for educational, defensive and authorized research purposes.

## 14. Author

**Amruthasree T S**

Research Project: Network Defender — Model Extraction and Evaluation

GitHub: https://github.com/amrutha-boop/Networks2026dec
