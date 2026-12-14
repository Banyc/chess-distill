# Where the encoding plateau is, and what was tried against it

The composed encoding reached 0.9660 at 792k × 2.88M. Everything below was an
attempt to go lower; the record of each is a gate row, and the summary is that
the input and the model are walled at this budget.

## Training longer

`checkpoints/descent-composed/c1`: the composed best line resumed for 12,000 more
steps at lr 1e-4 → 1e-5, saving every 2,000.

| step | kl |
|---|---|
| 2,000 | 0.9601 |
| 4,000 | 0.9645 |
| 6,000 | 0.9609 |
| 8,000 | 0.9654 |
| 10,000 | 0.9539 |
| 12,000 | 0.9616 |

The final is 0.0044 better than the start, 0.11× the 0.0389 spread, and the
saves oscillate by ±0.005 around it: that is the noise floor of a single seed,
not a trend. Training longer is exhausted.

## Four more input planes, at 48,000 samples

Each is the facts encoding plus one plane, read against `72k-single-48k-plain`
(1.4635) and the 0.0195 spread.

| arm | kl | Δ | ×spread | verdict |
|---|---|---|---|---|
| `72k-single-48k-hanging` | 1.4901 | +0.0266 | 1.36× | not a result |
| `72k-single-48k-safe` | 1.4708 | +0.0073 | 0.37× | inside |
| `72k-single-48k-rookfile` | 1.4761 | +0.0126 | 0.65× | inside |
| `72k-single-48k-passed` | 1.4738 | +0.0103 | 0.53× | inside |

Loose pieces, safe mobility, rook files and passed pawns add nothing: the one-ply
facts already carry the information a four-layer net can use at this budget.

## Three model changes, screened against the composed arm

| arm | kl | Δ vs 1.3798 | ×spread | verdict |
|---|---|---|---|---|
| `72k-single-48k-composedmob` | 1.3808 | +0.0010 | 0.05× | inside |
| `72k-single-48k-composed-6l` | 1.3758 | −0.0040 | 0.21× | inside |
| `72k-single-48k-composed-dff1024` | 1.3752 | −0.0046 | 0.24× | inside |

Per-role mobility, a six-layer stack and a twice-wide feed-forward are each
inside the spread. The 48,000-sample screen cannot resolve capacity — the model
sees 0.67 epochs — and the two capacity arms that did reach the full budget
before (`full-792k-wide` 1.0363, `full-792k-loop` 1.0493) both lost, so neither
of these is a candidate worth 5.5 h.

## What is left

The remaining distance is measured against the teacher's own floor: `H(p) =
0.8809` against 0.9616, so 0.081 nats. The student is better on the depth-10
holdout (0.9616) than on the depth-8 one (0.9885) while its corpus is mostly
depth 8, so the labels are the next axis rather than the architecture: a corpus
of the same positions labelled deeper, and the same positions with more of them.
`full-1192k-composed` — the composed encoding on the 1.19M-position corpus at the
same 2.88M samples — is the first of those and is running.
