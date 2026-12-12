# Haiku CLI runs: cost ledger

Rebuilt 2026-12-13 04:20 by `scripts/ai_eval/lean_ledger.py`. List cost = Claude's `total_cost_usd` (Haiku 5.5 API list prices, not what the subscription charges). `% 5h (est.)` = list cost / $0.116 per 1% (measured once: Sherlock 9-12 baseline). `% 5h (/usage)` = the difference of the readings the user typed into `haiku-usage-log.json`.

## Phase 0: first CLI baselines (production prompts, --json-schema)

List cost $0.140 (est. 1.2% of the 5-hour limit); /usage change: **not recorded**

| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pride-and-prejudice | 01:53 | 4 | 7,009 | 9 | 93,214 (all in) |  |  | 23,116 | 0.0233 | 0.0033 | 0 |
| the-adventures-of-sherlock-holmes | 02:00 | 4 | 34,150 | 50 | 479,182 (all in) |  |  | 114,836 | 0.1162 | 0.0034 | 0 |

## Phase 1a: lean smoke test

List cost $0.002 (est. 0.0% of the 5-hour limit); /usage change: **not recorded**

| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke/treasure-island.lean (recomputed per turn) | 03:12 | 1 | 1,918 | 2 | 4,707 | 5429 | 7629 | 779 | 0.0024 | 0.0013 | 0 |

## Phase 1: baseline and first lean on WoK, Treasure Island, Sherlock

List cost $0.481 (est. 4.1% of the 5-hour limit); /usage change: **not recorded**

| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the-adventures-of-sherlock-holmes.lean (recomputed per turn) | 03:35 | 4 | 34,150 | 12 | 69,731 | 184088 | 106736 | 42,553 | 0.0514 | 0.0015 | 0 |
| treasure-island.baseline | 03:15 | 9 | 16,759 | 20 | 73,815 | 33014 | 75379 | 44,847 | 0.0452 | 0.0027 | 0 |
| treasure-island.lean (recomputed per turn) | 03:18 | 9 | 16,759 | 4 | 34,788 | 39604 | 74728 | 44,031 | 0.0408 | 0.0024 | 0 |
| way-of-kings.baseline | 03:26 | 22 | 65,480 | 84 | 337,135 | 179081 | 341120 | 217,162 | 0.2123 | 0.0032 | 0 |
| way-of-kings.lean (recomputed per turn) | 03:33 | 22 | 65,480 | 31 | 185,778 | 261131 | 277230 | 109,003 | 0.1311 | 0.0020 | 0 |

## Phase 3: fixed lean on NEW chapters (continuing each book)

List cost $0.226 (est. 1.9% of the 5-hour limit); /usage change: **not recorded**

| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| the-adventures-of-sherlock-holmes.lean2 | 04:04 | 4 | 36,034 | 12 | 72,909 | 193888 | 114340 | 48,710 | 0.0565 | 0.0016 | 0 |
| treasure-island.lean2 | 04:01 | 13 | 28,316 | 8 | 61,434 | 73382 | 119525 | 61,878 | 0.0617 | 0.0022 | 0 |
| way-of-kings.lean2 | 04:09 | 11 | 56,050 | 18 | 141,329 | 226641 | 224139 | 93,039 | 0.1077 | 0.0019 | 0 |

## /usage snapshots (5-hour window includes ALL Claude Code use, this chat too)

| time | 5h window | week | phase | note |
|---|---|---|---|---|
| 2026-12-13 04:20:48 | 34% (resets Dec 13 at 7:09am (Asia/Calcutta)) | 20% |   | after phases 0-3 (about $0.85 list); window also holds this chat |

**All runs: $0.849 list, est. 7.3% of one 5-hour limit.**

Around each phase: `python3 scripts/ai_eval/usage_snapshot.py --phase KEY --before` and `--after`, then `python3 scripts/ai_eval/lean_ledger.py`.
