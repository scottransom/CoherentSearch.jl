# Changelog

## 1.1.0 (2026-12-14)

The version of the revised paper. The Monte Carlo results, the Parkes test
observation, and the scripts for the figures are at
[10.5281/zenodo.25181976](https://doi.org/10.5281/zenodo.25181976).

Fixed:

- **Broad pulses at the slow end of the band.** Below `maxdecim * lofreq` (0.6 Hz
  at the defaults) the shallower folds had not started, so the widest boxcars were
  never tried there. A 10%-duty pulse below 0.2 Hz lost about 20% of its S/N.
  Every fold now covers the whole band from `lofreq` up. Nothing at or above
  `lofreq` moves on the trial grid. Found by the paper's referee.
- **Harmonic removal at low rotation counts** merged unrelated candidates by
  chance (36% of random pairs at 100 rotations). It now tests ratios of integers
  up to `min(numharm, sqrt(r))` and within 0.25 bins, which keeps chance merges
  near 3% at any rotation count.
- The normalization check warned falsely on well-normalized data. It now reads the
  median power of 10,000 FFT bins straight from the file.
- The test suite failed on a fresh clone, because it read a simulated pulsar from
  a file that neither repository ships. `test/fixtures.jl` now generates it.

Added:

- `--deep`: a 120-harmonic pass below 5 Hz for slow pulsars with very narrow
  pulses, written to its own `_deep.cohout`.
- A comb filter (`remove_periodic`, `--noperiodic` turns it off), which removes
  candidates whose profile is many nearly equal peaks.
- `--dips`: search for negative-going boxcars (transits, eclipses).
- `bin/sift_candidates.py` handles `_deep.cohout` files, known-pulsar labels, and
  single observations, and scores S/N against DM.

Effect on the paper's Monte Carlo, from re-running part of it: 77.1% to 77.5%
of injections detected in white noise and 68.1% to 68.2% in red noise, at
unchanged thresholds. (That was run before the comb filter's last refinement,
which keeps a few more faint narrow pulsars.)

## 1.0.0 (2026-10-08)

First public release.
