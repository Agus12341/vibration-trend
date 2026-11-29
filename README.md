# vibration-trend

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Agus12341/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Agus12341/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty on make.fun.

`main.py` (Python 3, standard library only) reads each `.in` JSON line in
`MAKEFUN_INPUT_DIR` (default `/input`) - `{"timestamps": [...], "values": [...]}`
- and writes `{"label": ..., "onset_time": ...}` to the same-stem `.out` file
in `MAKEFUN_OUTPUT_DIR` (default `/output`).

How it works, in log space: a low idle level is identified and its runs of
3+ readings are treated as inactive periods. Rules A and B (fewer than 15
active readings, or an active span under 14 days) short-circuit to
`insufficient_data`. Isolated glitches are removed by a residual test against
a window-5 running median. Elevated segments that return to their local
pre-context level are classified as spikes (or excluded as transients and
bursts); the remaining series is scanned with prefix-sum changepoint models
for a step and for a rising trend, the shape decided by the post-changepoint
trend, and the onset estimated from where the smoothed series crosses
between the pre- and post-change levels (for a rise, by extrapolating the
mid-rise band back to the baseline). Confirmation counts and spans around
the onset, plus the rule C end-of-series test, gate every change label.
