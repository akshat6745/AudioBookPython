# Haiku CLI runs: cost ledger

Rebuilt 2026-12-13 13:29 by `scripts/ai_eval/lean_ledger.py`. List cost = Claude's `total_cost_usd` (Haiku 5.5 API list prices, not what the subscription charges). `% 5h (est.)` = list cost / $0.116 per 1% (measured once: Sherlock 9-12 baseline). `% 5h (/usage)` = the difference of the readings the user typed into `haiku-usage-log.json`.

## Phase 0: first CLI baselines (production prompts, --json-schema)

List cost $0.140 (est. 1.2% of the 5-hour limit); /usage change: **not recorded**

| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pride-and-prejudice | 01:53 | 4 | 7,009 | 9 | 93,214 (all in) |  |  | 23,116 | 0.0233 | 0.0033 | 0 |
| the-adventures-of-sherlock-holmes | 02:00 | 4 | 34,150 | 50 | 479,182 (all in) |  |  | 114,836 | 0.1162 | 0.0034 | 0 |

## Phase 1a: lean smoke test

List cost $0.007 (est. 0.1% of the 5-hour limit); /usage change: **not recorded**

| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smoke/treasure-island.lean (recomputed per turn) | 03:12 | 1 | 1,918 | 2 | 4,707 | 5429 | 7629 | 779 | 0.0024 | 0.0013 | 0 |
| smoke/treasure-island.probe-default | 04:49 | 1 | 1,858 | 2 | 4,758 | 7491 | 6388 | 1,437 | 0.0025 | 0.0013 | 0 |
| smoke/treasure-island.probe-think0 | 04:49 | 1 | 1,858 | 2 | 4,758 | 11268 | 2525 | 1,343 | 0.0018 | 0.0010 | 0 |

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

## Phase 5: Haiku thinking on vs off (same prompt)

List cost $0.107 (est. 0.9% of the 5-hour limit); /usage change: **+1.0%**

| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pride-and-prejudice.think-off | 04:59 | 3 | 5,657 | 2 | 12,560 | 15633 | 16681 | 4,487 | 0.0070 | 0.0012 | 0 |
| pride-and-prejudice.think-on | 05:00 | 3 | 5,657 | 2 | 12,560 | 27212 | 4704 | 4,126 | 0.0045 | 0.0008 | 0 |
| treasure-island.lean-all-8-11-nothink | 04:53 | 4 | 7,266 | 2 | 15,597 | 32946 | 5673 | 7,518 | 0.0068 | 0.0009 | 0 |
| treasure-island.lean-all-8-11-think0 | 04:52 | 4 | 7,266 | 2 | 15,597 | 33667 | 14700 | 15,304 | 0.0125 | 0.0017 | 0 |
| treasure-island.lean-all-8-11 | 04:51 | 4 | 7,266 | 2 | 15,597 | 19048 | 29789 | 18,532 | 0.0170 | 0.0023 | 0 |
| treasure-island.lean-v2-8-11 | 04:54 | 4 | 7,266 | 2 | 15,597 | 16643 | 22290 | 8,913 | 0.0106 | 0.0015 | 0 |
| treasure-island.lean-v3-8-11 | 04:56 | 4 | 7,266 | 2 | 15,597 | 34002 | 17169 | 17,675 | 0.0142 | 0.0020 | 0 |
| treasure-island.lean-v4-8-11 | 04:57 | 4 | 7,266 | 2 | 15,597 | 33286 | 6232 | 6,136 | 0.0062 | 0.0009 | 0 |
| treasure-island.think-off | 04:58 | 4 | 7,644 | 2 | 15,653 | 19445 | 23224 | 10,520 | 0.0117 | 0.0015 | 0 |
| treasure-island.think-on | 04:59 | 4 | 7,644 | 8 | 30,732 | 59131 | 28609 | 13,675 | 0.0162 | 0.0021 | 0 |

## Phase 6: thread notes on vs off on Way of Kings (new chapters)

List cost $0.089 (est. 0.8% of the 5-hour limit); /usage change: **+0.0%**

| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| way-of-kings.wok-threads-off | 05:05 | 5 | 24,432 | 9 | 60,130 | 95539 | 93917 | 37,405 | 0.0445 | 0.0018 | 0 |
| way-of-kings.wok-threads-on | 05:03 | 5 | 24,432 | 9 | 63,490 | 115597 | 96966 | 36,079 | 0.0449 | 0.0018 | 0 |

## Phase 7: final settings on a whole new novel (The Shining)

List cost $0.807 (est. 7.0% of the 5-hour limit); /usage change: **+3.0%**

| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| haunting-adeline-cat-and-mouse-duet-book.final-test | 05:24 | 5 | 22,338 | 8 | 49,610 | 59997 | 59077 | 15,406 | 0.0251 | 0.0011 | 0 |
| the-shining.final | 05:22 | 38 | 163,078 | 53 | 353,476 | 620973 | 593392 | 290,191 | 0.3053 | 0.0019 | 0 |
| the-well-of-ascension.final | 13:29 | 70 | 249,065 | 96 | 605,870 | 1010230 | 973236 | 423,262 | 0.4770 | 0.0019 | 0 |

## Phase 4: single-setting runs (one lean piece off)

List cost $0.320 (est. 2.8% of the 5-hour limit); /usage change: **+4.0%**. chat open during runs

| run | ended | chapters | words | calls | in (uncached) | cache read | cache write | out | list $ | $ per 1k words | invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pride-and-prejudice.lean-all | 04:36 | 6 | 7,766 | 2 | 16,395 | 19846 | 40857 | 29,384 | 0.0247 | 0.0032 | 0 |
| pride-and-prejudice.lean-no-big | 04:39 | 6 | 7,766 | 10 | 19,396 | 89104 | 43592 | 24,101 | 0.0236 | 0.0030 | 0 |
| pride-and-prejudice.lean-no-compact | 04:42 | 6 | 7,766 | 2 | 16,395 | 19800 | 36768 | 24,400 | 0.0214 | 0.0028 | 0 |
| pride-and-prejudice.lean-no-effort-low | 04:43 | 6 | 7,766 | 2 | 16,395 | 35261 | 16102 | 20,824 | 0.0156 | 0.0020 | 0 |
| pride-and-prejudice.lean-no-pack | 04:45 | 6 | 7,766 | 13 | 23,543 | 48796 | 48845 | 25,588 | 0.0254 | 0.0033 | 0 |
| pride-and-prejudice.lean-no-prompt-json | 04:40 | 6 | 7,766 | 2 | 16,395 | 6054 | 41792 | 23,596 | 0.0219 | 0.0028 | 0 |
| pride-and-prejudice.lean-no-session | 04:37 | 6 | 7,766 | 7 | 32,125 | 12635 | 32341 | 11,578 | 0.0156 | 0.0020 | 0 |
| pride-and-prejudice.lean-no-threads | 04:46 | 6 | 7,766 | 2 | 16,373 | 19115 | 27203 | 15,549 | 0.0150 | 0.0019 | 0 |
| treasure-island.lean-all | 04:24 | 4 | 8,760 | 2 | 17,072 | 20522 | 26765 | 13,595 | 0.0141 | 0.0016 | 0 |
| treasure-island.lean-no-big | 04:27 | 4 | 8,760 | 11 | 21,403 | 68112 | 39258 | 18,419 | 0.0199 | 0.0023 | 0 |
| treasure-island.lean-no-compact | 04:30 | 4 | 8,760 | 2 | 17,072 | 18647 | 40774 | 24,189 | 0.0221 | 0.0025 | 0 |
| treasure-island.lean-no-effort-low | 04:32 | 4 | 8,760 | 2 | 17,072 | 36612 | 22474 | 26,934 | 0.0200 | 0.0023 | 0 |
| treasure-island.lean-no-pack | 04:33 | 4 | 8,760 | 8 | 21,367 | 33732 | 41545 | 19,918 | 0.0207 | 0.0024 | 0 |
| treasure-island.lean-no-prompt-json | 04:28 | 4 | 8,760 | 2 | 17,072 | 0 | 44794 | 22,269 | 0.0218 | 0.0025 | 0 |
| treasure-island.lean-no-session | 04:26 | 4 | 8,760 | 5 | 32,110 | 7220 | 32595 | 22,122 | 0.0209 | 0.0024 | 0 |
| treasure-island.lean-no-threads | 04:35 | 4 | 8,760 | 2 | 17,050 | 18287 | 32058 | 17,853 | 0.0172 | 0.0020 | 0 |

## /usage snapshots (5-hour window includes ALL Claude Code use, this chat too)

| time | 5h window | week | phase | note |
|---|---|---|---|---|
| 2026-12-13 04:20:48 | 34% (resets Dec 13 at 7:09am (Asia/Calcutta)) | 20% |   | after phases 0-3 (about $0.85 list); window also holds this chat |
| 2026-12-13 04:23:19 | 35% (resets Dec 13 at 7:10am (Asia/Calcutta)) | 20% | p4 before | chat open during runs |
| 2026-12-13 04:46:58 | 39% (resets Dec 13 at 7:10am (Asia/Calcutta)) | 21% | p4 after |  |
| 2026-12-13 04:57:34 | 43% (resets Dec 13 at 7:10am (Asia/Calcutta)) | 22% | p5 before |  |
| 2026-12-13 05:00:18 | 44% (resets Dec 13 at 7:10am (Asia/Calcutta)) | 22% | p5 after |  |
| 2026-12-13 05:01:39 | 45% (resets Dec 13 at 7:10am (Asia/Calcutta)) | 22% | p6 before |  |
| 2026-12-13 05:05:33 | 45% (resets Dec 13 at 7:09am (Asia/Calcutta)) | 22% | p6 after |  |
| 2026-12-13 05:07:29 | 47% (resets Dec 13 at 7:09am (Asia/Calcutta)) | 22% | p7 before |  |
| 2026-12-13 05:22:52 | 50% (resets Dec 13 at 7:10am (Asia/Calcutta)) | 22% | p7 after |  |
| 2026-12-13 13:06:18 | 4% (resets Dec 13 at 2:30pm (Asia/Calcutta)) | 23% | p8 before | 70 chapters, 249k words |
| 2026-12-13 13:29:21 | 19% (resets Dec 13 at 2:30pm (Asia/Calcutta)) | 25% | p8 after |  |

**All runs: $2.176 list, est. 18.8% of one 5-hour limit.**

Around each phase: `python3 scripts/ai_eval/usage_snapshot.py --phase KEY --before` and `--after`, then `python3 scripts/ai_eval/lean_ledger.py`.
