# Design

## The position

Shakmaty owns the rules: legal move generation, castling and en passant rights,
checkmate, stalemate, repetition and insufficient material. Building a graph of
own move generation would duplicate work that is already verified by perft, and
a single illegal move in the data poisons the target distribution.

Positions are `shakmaty::Chess`; `board::position` wraps FEN in and out and
delegates everything else.

## The move index

A move is named by `(origin, destination, promotion)`:

```
index = ((origin · 64) + destination) · 5 + promotion
```

with promotion ordered `none, knight, bishop, rook, queen`. The policy therefore
has `64 · 64 · 5 = 20480` outputs, and every one of them fits one `u16`, so a
recorded score costs six bytes.

Castling is indexed by the king's origin and destination (`e1g1`, `e1c1`,
`e8g8`, `e8c8`) — the squares UCI uses — not by the rook square Shakmaty's
`Move::to` reports. A normal king move never reaches those squares, so the two
cases cannot collide.

Most combinations are illegal in any given position. The index is kept dense and
the legal ones are marked by a mask; the model never learns legality from the
data, and the loss and play cannot select an illegal index.

## The input planes

Two encodings are written, and they are nested. `placement` carries the pieces
and the state the rules read with them — 26 planes. `facts` adds one ply of what
is already true of those pieces — 34. A checkpoint records which one its weights
were built for in its `model.toml`; when the file predates the key the loader
reads it off the embedding's width, because the weights are what a graph has to
match.

Planes of 64 values, indexed `plane · 64 + square` with `a1 = 0` and `h8 = 63`:

| planes | content |
|--------|---------|
| 0–5 | white pawn, knight, bishop, rook, queen, king |
| 6–11 | black pawn, knight, bishop, rook, queen, king |
| 12 | side to move, 1 for white |
| 13–16 | castling rights: white kingside, white queenside, black kingside, black queenside |
| 17–24 | en passant file, one-hot, all zero when the position has no en passant square |
| 25 | halfmove clock / 100, capped at 1 |
| 26–27 | squares attacked by a white / black piece |
| 28–29 | squares attacked by a white / black pawn |
| 30 | legal moves the side to move has from that square, over 27 |
| 31 | a side-to-move piece there, attacked by the opponent |
| 32 | an opponent piece there, attacked by the side to move |
| 33 | material balance, white minus black, in pawns over 10, clamped |

The encoding is lossless apart from the capped clock, and the first layer learns
what to make of it. Piece planes are one-hot so that a piece's colour and role
are never conflated by a magnitude.

The last eight planes, written only by `facts`, are one-ply facts about the same
position: what attacks what, where
the side to move can go, which of its pieces are attacked, which of the
opponent's are, and the material count. They add nothing a search could not
recover from the placement planes — they are there because a four-layer net
reading placement alone has to recompute them, and it does not fully. Measured
once at 48,000 samples on the 72,000-position corpus, adding them moved the
holdout KL from 1.6765 to 1.4537 and the value error from 0.6949 to 0.1472
(`docs/runs/planes-arms.md`), one seed per arm.

## The network

```
planes [B, planes, 64]
  transpose                       → [B, 64, planes]
  dense(planes → d_model) per square → [B, 64, d_model]
  + 2-D square encoding [64, d_model]          (fixed, no parameters)

for each of n_layers:
  x = x + attention(norm(x))
  x = x + ff_out(gelu(ff_in(norm(x))))

norm(x)                           → [B, 64, d_model]

policy head:
  destination = dense(d_model)  per square      → [B, 64, d_model]
  pairs = x · destinationᵀ / sqrt(d_model)      → [B, 64, 64]
  promotions = dense(d_model → 4)               → [B, 64, 4]
  logit(from, to) = pairs[from, to]
  logit(from, to, promo) = pairs[from, to] + promotions[from, promo]
  gather the legal indices                      → [Σ|L_n|]

value head:
  mean over the 64 tokens                       → [B, d_model]
  dense(d_model → 1), tanh                     → [B]
```

Each square is one token. Attention is unconstrained over the 64 tokens: a
position is a complete graph, and the reach of a bishop is exactly the kind of
relation attention can express. Pre-normalisation keeps the residual stream
unscaled so depth adds capacity without amplifying the signal.

`figures/attention-dataflow.scene` is that dataflow drawn in space for one
position: a slab per tensor, an arrow per function, x the stage, y the width,
z the 64 squares, and the yellow ticks the row of one square carried through.
`m3d figures/attention-dataflow.scene` opens it; the PNG beside it is
`m3d figures/attention-dataflow.scene -o figures/attention-dataflow.png`.

`figures/head-split.scene` is the one step that is a regrouping rather than a
computation: a token's 384 `q, k, v` numbers, 24 cells read as
`which*128 + head*16 + t`, with head 3 taken out to show that `8` is `n_heads`
and `16` is `d_model / n_heads`. `m2d figures/head-split.scene`.

The square's identity is geometry, so it is encoded mechanically: half of
`d_model` carries sinusoids of `file / 7` and the other half sinusoids of
`rank / 7`, each on the transformer's `10000^(2k/n)` frequency schedule. Two axes
rather than one index, because a linear index makes `h1` and `a2` neighbours and
`a1` and `h8` maximally distant. Each dimension is centered on the board: its
mean over the eight values is subtracted, so every dimension sums to zero across
the 64 squares and the encoding says *where* a square is, never how many squares
there are. No parameters and no checkpoint entry: the table is rebuilt from the
square number, which is why a checkpoint now holds 8,192 fewer parameters at
`d_model = 128`.

The norm is RMSNorm: `x / sqrt(mean(x²) + ε)` scaled by a learned gain vector.
It rescales each token to unit root-mean-square without subtracting the mean, so
it holds one parameter per dimension instead of LayerNorm's gain and bias, and
one reduction instead of two. The output's length is `sqrt(d)` rather than `1`,
which keeps every channel inside `[-1, 1]` however wide the model grows. The
residual stream itself is never normalised — the path stays linear — and the
stack's output is normalised once, before the policy head.

The head scores ordered square pairs with a scaled dot product, which makes the
`from → to` score a function of both squares; the promotion term depends only on
the origin, and the mask removes the pairs that are not promotions.

## One ply of lookahead

`src/model/lookahead.rs` can score a move by the position it leads to:

```
score(m) = logit(m) + 4 * (-v(child(p, m)))
```

The negation is the convention, not a detail: `v` is signed for the side to move,
and the child's side to move is the opponent. Only the top `lookahead` candidates
by the prior are scored, so a step costs `lookahead` extra positions per position
instead of one per legal move, and the gradient runs through those children as
well as through the parent's own pass. No parameters are added — the children go
through the same trunk, which is what makes the rule a policy improvement rather
than a second network.

`lookahead` sits in `model.toml` rather than in the train config because it
changes the forward pass: a checkpoint trained with it is scored and played with
it, and a checkpoint without the key behaves exactly as before. Both backends
implement it. The measurement at 48,000 samples is negative — KL 1.4716 without,
1.5065 with, 0.90× the seed spread — while top-1 and overlap both improve;
`docs/runs/lookahead.md` has the pair and the reading.

`plies` in the same file decides how deep that score is taken:

```
score(p, 0) = v(p)                                  the trunk's value
score(p, k) = max over the top candidates of -score(child(p, m), k - 1)
```

So `plies = 1` is the child's own value and `plies = 2` is the best of the
opponent's replies — `-min` over the grandchildren, which is why a node's
children are laid out in a padded `[nodes × candidates]` block and reduced with
one `min` whose padding is masked out. Both levels go through the same weights,
and a checkpoint records its depth for the same reason it records `lookahead`.
Two is the limit the code implements; the recursion is rejected above it rather
than silently flattened.

A finished child is a special case the rule has to name, because it has no
replies to weigh. At **two plies** it takes its terminal value — 0 for stalemate,
−1 for checkmate, from its own side to move — rather than a trunk estimate,
because the trunk's opinion of a finished game is not the game's result. At **one
ply** the rule stays "minus the child's value" for every child: that is the
arithmetic the depth-1 records in `docs/runs/` were trained with, and it
reproduces them exactly (1.5065, 1.2619 and 1.4716 checked after the change).
The asymmetry is deliberate and is the reason a depth-1 checkpoint stays
comparable to itself across the addition of `plies`.

## The objective

`docs/loss.md` derives it. In one line: the loss is `-Σ p log q`, with `p` the
softmax of Stockfish's MultiPV scores and `q` the softmax of the model's logits
over the legal indices. Minimizing it minimizes `KL(p ‖ q)`; its gradient with
respect to a logit is `q - p`.

The value head adds a second objective: mean squared error against
`tanh(s / 400)`, where `s` is the score of Stockfish's own best line in
centipawns from the side to move. Four pawns becomes `tanh(1) = 0.76` and a
mate saturates at ±1. The scale compresses a large advantage instead of clipping
it, and the sign is the side to move's, so one head reads both players'
positions. The two objectives share the encoder and are summed for one backward
pass: `policy + value`, with the logged `loss` column staying the policy cross
entropy and `value` its own column.

## The shard format

```
"CDST"                      magic
version: u16                = 1
temperature_cp: f32
mate_cp: f32
then, per record:
  tag: u8                   1 = record follows, 0 = end of shard
  fen_len: u16
  fen: bytes
  move_count: u16
  move_count × { move: u16, cp: i16, mate: i16 }
```

Little-endian throughout. The header stores the teacher parameters so that a
shard is self-describing and the temperature can be changed at training time
without regenerating the data. Scores are stored raw rather than as
probabilities for the same reason; `data::sample` computes the distribution.

The end tag is what distinguishes a complete shard from a truncated one: a
generator killed mid-write leaves a file that fails to read instead of a short
but valid-looking input.

## Training

One step: batch of samples → forward → cross entropy + value MSE → backward →
AdamW, with `metrics.csv` recording the policy loss, its KL decomposition, the
overlap, and the value error per step.
Shards are read in file-name order and rewound at the end, so `steps` alone
determines the run length. The learning rate warms up linearly and decays
cosine to a tenth of the peak. Checkpoints are a directory holding
`model.toml` (the shape) and `model.safetensors` (the weights), so a checkpoint
cannot be loaded into the wrong architecture.

A record whose position has no legal move is skipped and counted; it is the only
case where a position cannot be labelled.

## Data generation

`generate` plays random games from the initial position. Every position on the
way is labelled with a `position fen` + `go depth D` exchange with one long-lived
Stockfish process, and the MultiPV lines are matched back against the legal move
list of the position. Random play is the cheapest source of legal, diverse
positions; because it is deterministic from `--seed`, a shard can be regenerated
exactly.

The teacher's `pv` move is the one scored: MultiPV ranks the first move of each
line, not the whole line.
