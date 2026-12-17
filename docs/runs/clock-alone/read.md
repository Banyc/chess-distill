# Alone clock measurements for the two configurations

Both were run after every other trainer had been stopped, so each is an
uncontended measurement of the configuration. They exist because the two arms'
own long runs overlapped other processes: the chains' clocks are contended, and
these short runs are what the per-step cost is read from.

| configuration | config | steps | wall | s/step |
|---|---|---|---|---|
| wide, 192/5/12 on composed | `wide.toml` | 2,000 | 676 s | 0.34 |
| composed + lookahead 64, one ply | `la64.toml` | 500 | 507 s | 1.01 |

Both start from a fresh initialisation on `data/corpus-792k`, `--out` under
`checkpoints/clock-alone-*`; neither is a scored arm. Extrapolated to the full
90,000-step recipe the lookahead configuration would be about 25 h alone, and
the wide configuration about 8.5 h.
