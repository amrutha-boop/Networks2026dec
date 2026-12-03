============================================================
                  TASK 5 NARRATIVE
============================================================

TASK 5 — ENTROPY-BASED ACTIVE LEARNING
=======================================

STEP 1 — START FROM THE PREVIOUS CLONE

The experiment starts with the clone trained using the previous
5,000 firewall queries. This represents the current state of the
clone before applying the new Task 5 strategy.


STEP 2 — ESTABLISH THE BASELINE

The 5,000-query clone is evaluated on an untouched 20% test set.

This produces the baseline fidelity.

The test set is kept unchanged throughout the experiment so that
any improvement can be attributed to the additional 1,000 queries.


STEP 3 — CREATE A LARGE UNLABELED POOL

A pool of 20,000 network-flow samples is selected from the
CIC-IDS2017 data.

The clone receives only the eight network-flow features.

The true firewall labels are not provided to the clone.


STEP 4 — LET THE CLONE MAKE PREDICTIONS

The existing clone predicts a malicious probability for every
one of the 20,000 unlabeled samples.

For example:

    probability = 0.98
    -> very confident

    probability = 0.51
    -> very uncertain


STEP 5 — CALCULATE SHANNON ENTROPY

For every prediction p, Shannon entropy is calculated as:

H(p) = -p log2(p) - (1-p) log2(1-p)

Entropy measures uncertainty.

The maximum possible entropy is 1.

This occurs when:

    p = 0.5


Therefore:

    p close to 0 or 1
        -> low entropy
        -> confident prediction

    p close to 0.5
        -> high entropy
        -> uncertain prediction


STEP 6 — SELECT THE TOP 1,000

The 20,000 samples are sorted by entropy.

Only the 1,000 samples with the highest entropy are selected.

These are the samples about which the clone is most uncertain.


STEP 7 — QUERY THE FIREWALL

The selected 1,000 samples are sent to the black-box firewall.

The firewall returns their true binary responses:

    0 = BENIGN
    1 = MALICIOUS

The clone did not receive these labels before selecting the
samples.


STEP 8 — AUGMENT THE TRAINING DATA

The 1,000 newly labeled samples are added to the previous clone
training data.

Therefore:

    Previous training data
             +
    1,000 entropy-selected samples
             =
    New training data


STEP 9 — RETRAIN THE CLONE

The clone is retrained from scratch using the enlarged training
dataset.

The purpose is to determine whether the uncertainty-selected
samples contain useful information that was missing from the
previous training data.


STEP 10 — FINAL EVALUATION

The improved clone is evaluated on the exact same untouched
test set used for the baseline.

This gives a fair comparison between:

    Previous 5,000-query clone

and

    5,000-query clone + 1,000 entropy-selected queries


STEP 11 — MEASURE THE FIDELITY JUMP

The main result is:

    New fidelity - Baseline fidelity

A positive value means that the entropy-selected queries improved
the clone's agreement with the firewall.


WHY THIS IS DIFFERENT FROM THE PREVIOUS METHOD
===============================================

The previous experiments used methods such as random sampling,
boundary distance, Jacobian magnitude, or combined importance.

Task 5 deliberately removes those additional importance measures.

The only criterion used to select new queries is:

    SHANNON ENTROPY

Therefore, Task 5 tests whether the clone can use its own
prediction uncertainty to decide which samples are most useful
to query.

This is an active-learning strategy.

Instead of asking the firewall about arbitrary traffic, the clone
actively chooses the traffic from which it expects to learn the
most.


