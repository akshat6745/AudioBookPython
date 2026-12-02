# Run 8 — 2026-12-03 — Qwen3-30B-A3B (GPTQ Int4), prompt v2, six books, Kaggle 2×T4

Books (first 15 chapters each, fixed parser): The Way of Kings, Moby-Dick, The
Count of Monte Cristo, A Knight of the Seven Kingdoms, Jane Eyre, Dreadgod.
Queued 2 h for a GPU (no quota used). Session 31.5 min: install 5.1 min
(weights download 3.3 min, overlapped), vLLM start 4.7 min, analysis ~14 min,
then ~7 min waiting on in-flight calls (fixed: firm stop at TOTAL-1 min).

| chapters | failed | bad JSON | speaker precision | coverage | names grounded | summary grounded |
|---|---|---|---|---|---|---|
| 60 | 1 (timeout) | 0 | 97% (663 silver) | 97% | 99% | 92% |

- 22 front-matter chapters flagged non-story (title, copyright, contents,
  prefaces, acknowledgements, Moby-Dick's "Extracts"); no short front matter
  left marked as story.
- Failure: The Mystery Knight (36k-word novella, ~8 parts at once) hit the
  300 s request timeout (fixed: 600 s + one retry).
- Summaries read well (Monte Cristo conspiracy, Jane Eyre red-room, Way of
  Kings Cenn/Kaladin). Novella-length chapters compress to ~40 words.
- Same person under several names, splitting speakers too: Villefort /
  M. de Villefort, Kaladin / Kaladin Stormblessed, Ser Eustace / Ser Eustace
  Osgrey, Bennis / Ser Bennis of the Brown Shield, Pride / Akura Pride.
- First-person narrators: Jane Eyre's lines attributed to "Jane Eyre"; Moby-Dick's
  narrator lines mostly unattributed.
