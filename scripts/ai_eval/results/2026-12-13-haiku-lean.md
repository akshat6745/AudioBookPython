# Haiku "lean" mode: what we measured (2026-12-13)

Runner: `scripts/ai_eval/haiku_cli_eval.py --lean` (code: `haiku_lean.py`). Production `insights.py` and the Qwen settings are untouched.
Costs and /usage readings per phase: `haiku-usage-ledger.md` (rebuild with `lean_ledger.py`; readings via `usage_snapshot.py`).
Run outputs stay local (`downloads/ai_eval/haiku-cli/*.jsonl`, git-ignored).

## Final defaults (each is a switch)
On: one CLI session per story unit (`session`), one story turn per chapter and ~150 speaker lines per turn (`big`), JSON format in
the prompt instead of `--json-schema` (`prompt_json`), compact rows (`compact`), `--effort low`, thinking off as far as the CLI
allows (`think_off`), packing small chapters up to ~9k words (`pack`). Off: thread notes and tails (`--threads`), previous-chapter
summary (`--prev-summary`).

## Evidence
| Question | Result |
|---|---|
| Lean vs production prompts (Sherlock 9-12, WoK 1-22, TI 16-24) | 10-56% cheaper, 2-4x fewer calls |
| One setting off, same 16.5k words (59 hand-judged disputed lines) | all-on 51 right / session off 21 / pack off 26 / big off 35 / compact off 40 / effort-low off 43 / prompt_json off 52 / threads off 56 |
| Cost of each piece | prompt_json +13%, compact +12%, big +12% (many more calls), pack +19% when off; session off is cheaper but much worse |
| Thread notes (WoK new chapters, same cost) | off clearly better: on gave 8 lines to the wrong character and left 13 of Syl's lines blank |
| Thinking | not the effort setting: Haiku's hidden thinking was ~70% of output tokens on big prompts. `CLAUDE_CODE_DISABLE_THINKING=1` (first turn) and `MAX_THINKING_TOKENS=0` (resumed turn) stop it in most, not all, turns (The Shining: 206k of 290k output tokens still thinking). Quality on/off: equal on a 7-chapter sample |
| The Shining, 38 chapters / 163k words, final settings | 53 calls, $0.305 list, 0 failed chapters, 2,228 attributed lines; 24 of 26 random lines right (2 were narration paragraphs holding a quote) |
| Haunting Adeline, 5 most explicit unanalysed chapters (22k words) | 0 refusals, 0 failures, 8 calls, $0.025 |

## Known issues
- Name variants of one person can survive as two characters ("Hallorann" 197 lines vs "Dick Hallorann" 44): two voices. Production's merge keeps names the model listed separately in one chapter apart.
- Narration paragraphs that contain a quotation can get a character's name.
- Thinking cannot be fully switched off through the CLI; the API can (`thinking: {type: "disabled"}`), and Batch API is 50% off. Production must use the API, not a subscription.
- The Shining epub has no chapter markup (the app's parser gives 6 blocks of ~27k words); the local run used `split_big_chapters.py`, so paragraph numbers do not match what the app would serve.
- Hand-checks were samples or disputed-line lists, not every line.
