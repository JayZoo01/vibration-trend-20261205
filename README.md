# Vibration Trend Classification

`main.py` (Python 3.13, stdlib only) reads one JSON line
(`timestamps`, `values`) from `$MAKEFUN_INPUT_DIR/<id>.in` and writes one
JSON line (`label`, `onset_time`) to `$MAKEFUN_OUTPUT_DIR/<id>.out`.

Method, in log-amplitude space: peel the low inactive "floor" cluster,
drop isolated glitches, apply the A/B insufficient-data rules, detect a
spike as a bump that recovers, otherwise find the change point with a
two-line fit (sharp local edge for step/spike onset; averaged
upper-level-track split and transition-zone departure for rise onset),
and check rule C for a short elevated tail. Deterministic, O(n log n).
