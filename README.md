# Undervisited Radar

![live](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/DropsterMind/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/DropsterMind/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)

A Node 22 entry (`main.ts`) that ranks undervisited games by their
probability of breaking out. It scores each eligible game (under 25,000
visits) with a fitted logistic model over its recent daily-visit
trajectory, favorites-per-visit, session length, age, and the growth
drift of the already-popular catalog, then applies a conservative
selection policy that only names games when a genuine breakout
candidate is present.

For each test it reads the single file in `/input/<id>.in` and writes
`/output/<id>.out` as `{"ranked":[...]}` with at most 10 ids. It is
deterministic and runs well within the time limit. Locally it also
accepts an input path and an output path as command-line arguments.
