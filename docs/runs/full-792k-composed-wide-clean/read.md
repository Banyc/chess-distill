# The clean run of the wide configuration: what it measured, and what it did not

Eighteen sequential 10,000-step processes, each waiting for the device to be free
before starting, chained through their saves to 180,000 steps = 5,760,000 samples.
Every chunk ran alone; the per-chunk walls are in `run.txt`'s clock line, 3,844 s
to 4,303 s, and no two processes ever overlapped.

It scored **1.1070**, top-1 0.4735, overlap 0.2944 — far worse than the 0.9662 of
`full-792k-composed-wide`, and the difference is the schedule, not the constraint:
each 10,000-step chunk restarts a cosine from 3e-4 to 3e-5, so the learning rate
sawtooths eighteen times, where the ladder arm runs six cycles of 6,000, 6,000,
12,000, 18,500, 18,000 and 17,500 steps plus a slow 12,000-step tail at 1e-4. A
sawtooth of short cycles is a worse recipe, and this run is evidence of that
rather than a like-for-like comparison.

So this run's contribution is the clock and the constraint: the configuration's
cost measured alone is ~0.4 s/step (chunk walls above), and the arm can be taken
to 5.76M samples with one process at a time. The KL of the wide arm remains the
ladder chain's 0.9662, whose own clocks are contended and are not used for any
speed claim.
