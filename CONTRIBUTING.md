# Contributing to Parallel Planner

Useful contributions include small reproducible training cases, new model importers, better scheduling and memory models, and tests that expose incorrect predictions.

## Run from a checkout

Use Python 3.10 or later in a virtual environment. From the repository root, install the test dependencies and run the suite.

```bash
python -m pip install -e ".[test,exact]"
python -m pytest -q
```

The `exact` extra enables the optional OR-Tools partitioner. PyTorch integration tests also need the `torch` extra. If you only changed one component, start with the relevant test file and include any skips in your test summary.

## Report a prediction error

Share a minimal, sanitized YAML or JSON case, the exact command and commit, and the predicted and observed values with units. Include the model architecture, sequence length, global and microbatch sizes, optimizer and precision, parallel degrees, GPU count, topology, and software versions when available.

- For a timing issue, say which steps were timed and whether the window included the data loader, synchronization, gradient clipping and optimizer updates. Distinguish aggregate throughput from tokens per second per GPU.
- For a memory issue, distinguish peak allocated, peak reserved and total device usage. Include the failing phase and rank when known. A batch size above the largest reported success is not evidence of OOM.
- For an MoE issue, source-rank by expert assignment counts, dispatch precision and the padding location are especially useful.

Remove credentials, machine identifiers, private paths, text samples and weights. Link to the original source and identify its version. Only include material you have permission to share.

## Propose a change

Explain the mechanism and units. Add a small test with a hand-computable result, a conservation check or an independent enumeration. For a scheduler change, check dependency order and resource contention. For memory changes, show which tensors are live together at the predicted peak.

Keep measured throughput and OOM labels out of the predictor. Report both improvements and regressions on a fixed set. For a new independent evaluation, publish the inclusion rules, freeze the inputs and predictions before scoring, and account for rejected configurations. Once a sample informs a change, call subsequent comparisons replays.

In your pull request, summarize the change, the commands you ran and any assumptions a reviewer should verify. State whether your result is an analytical bound, a simulation or a hardware measurement.
