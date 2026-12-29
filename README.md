# Probe Planner

Open [index.html](index.html) with `probe-data.js` in the same folder. Pick a recorded cycle and advance the adaptive and fixed plans at equal counts. Each revealed sensor shows its original cycle summary and updates the estimated leakage state. The answer can be revealed independently from the model's conclusion.

The adaptive policy chooses the available sensor with the lowest expected posterior entropy. The interactive fixed plan uses the best three-channel subset on the training data for that fold. The evaluation table also shows a separate fixed order chosen by marginal information gain and the best fixed subset for each budget.

## What we measured

Five-sensor replay on 2,205 UCI test-rig cycles. Five-fold cross-validation holds out entire combinations of cooler, valve and accumulator settings. The learner estimates the three pump-leakage levels after a fixed number of readings. These estimates are uncalibrated. The app's optional displayed conclusion threshold is not applied in the benchmark.

| Readings | Adaptive F1 | Marginal fixed F1 | Optimized fixed F1 |
| ---: | ---: | ---: | ---: |
| 1 | 0.733 | 0.733 | 0.733 |
| 2 | 0.725 | 0.715 | 0.771 |
| 3 | 0.775 | 0.774 | 0.759 |
| 5 | 0.767 | 0.767 | 0.767 |

The result does not establish a consistent adaptive advantage. At two readings, the optimized fixed baseline made 1,837 correct predictions versus 1,760 for adaptive. At three, adaptive made 1,872 versus 1,871 for marginal fixed. All cycles came from one test rig. The task is to reveal recorded measurements, with no new physical interventions or measured time savings.

## Reproduce

With Python and NumPy installed, download the official [UCI archive](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems), then run from the project directory.

```sh
python3 research/build_demo_data.py /path/to/uci-hydraulics.zip probe-data.js --without-temperature
```

Data attribution goes to Helwig, Pignanelli and Schütze (2015), [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21), licensed under CC BY 4.0. The browser data contains fitted parameters, metrics and summaries for three recorded cycles. See [the idea selection notes](research/IDEA-SELECTION.md) for prior work.

Perplexity models assisted with research, code generation and review. Codex integrated and verified the results.
