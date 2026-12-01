# Architecture Notes

## Task definition

Given a learner's historical interactions `H_t = {(s_i, y_i, d_i)}_{i=1..t}` and a candidate next item `(s_{t+1}, d_{t+1})`, estimate:

`P(y_(t+1) = 1 | H_t, s_(t+1), d_(t+1))`.

Here `s` is a concept identifier, `y` is correctness, and `d` is normalized item difficulty.

## Data flow

1. Past concept IDs, outcomes, and difficulty values are embedded/projected into event vectors.
2. A two-layer GRU emits a causal sequence of learner-state representations.
3. The next-item concept and difficulty form an item query.
4. Query-to-history attention is masked so prediction at position `t` cannot attend to states after `t`.
5. A prediction MLP combines the current recurrent state, attended history context, query projection, and concept embedding.
6. Binary cross-entropy trains the predicted next-response probability.

## Leakage controls

Training inputs are interaction events `0..T-2`; labels and query fields refer to events `1..T-1`. The current target correctness is not part of the input. Data partitions are made over complete learner sequences.

A unit test changes a future history event and verifies that earlier output positions do not change, exercising the causal attention and recurrent path.

## Current evaluation

The synthetic test data is held out by learner. A Beta-smoothed personal historical-accuracy predictor provides a simple baseline. The model is evaluated with ROC-AUC, accuracy, Brier score, log loss, and expected calibration error.

The one-seed report is reproducible evidence for the implementation on the included simulator only. It is not an external benchmark result.
