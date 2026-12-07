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

26 planes of 64 values, indexed `plane · 64 + square` with `a1 = 0` and
`h8 = 63`:

| planes | content |
|--------|---------|
| 0–5 | white pawn, knight, bishop, rook, queen, king |
| 6–11 | black pawn, knight, bishop, rook, queen, king |
| 12 | side to move, 1 for white |
| 13–16 | castling rights: white kingside, white queenside, black kingside, black queenside |
| 17–24 | en passant file, one-hot, all zero when the position has no en passant square |
| 25 | halfmove clock / 100, capped at 1 |

The encoding is lossless apart from the capped clock, and the first layer learns
what to make of it. Piece planes are one-hot so that a piece's colour and role
are never conflated by a magnitude.

## The network

```
planes [B, 26, 64]
  transpose                       → [B, 64, 26]
  dense(26 → d_model) per square  → [B, 64, d_model]
  + position embedding [64, d_model]

for each of n_layers:
  x = x + attention(norm(x))
  x = x + ff_out(gelu(ff_in(norm(x))))

norm(x)                           → [B, 64, d_model]

  destination = dense(d_model)  per square      → [B, 64, d_model]
  pairs = x · destinationᵀ / sqrt(d_model)      → [B, 64, 64]
  promotions = dense(d_model → 4)               → [B, 64, 4]
  planes 1..4 = pairs + promotions[origin]
  concat planes 0..4                            → [B, 64, 64, 5]
  flatten                                       → [B, 20480]
```

Each square is one token. Attention is unconstrained over the 64 tokens: a
position is a complete graph, and the reach of a bishop is exactly the kind of
relation attention can express. Pre-normalisation keeps the residual stream
unscaled so depth adds capacity without amplifying the signal.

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

## The objective

`docs/loss.md` derives it. In one line: the loss is `-Σ p log q`, with `p` the
softmax of Stockfish's MultiPV scores and `q` the softmax of the model's logits
over the legal indices. Minimizing it minimizes `KL(p ‖ q)`; its gradient with
respect to a logit is `q - p`.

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

One step: batch of samples → forward → masked cross entropy → backward → AdamW.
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
