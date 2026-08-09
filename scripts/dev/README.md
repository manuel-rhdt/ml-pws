# Development scripts

Nothing here produces a figure or table in the paper. These are diagnostics kept
for transparency; they are not part of the reproduction pipeline and are not
covered by the test suite.

- `compare_mi.py` — side-by-side comparison of MI estimators on the channel-capacity
  stimulus, used while tuning the optimiser.
- `test_reinforce_snr.py` — signal-to-noise comparison of the direct and REINFORCE
  gradient estimators, used to decide which channel-capacity gradient to use.
  Despite the name it is not a unit test and pytest does not collect it.

For the actual reproduction targets see the reproduction map in the top-level README.
