# Speaking Books: how it all works

Checked against the code and the live server on 2026-12-23. Counts and settings are from that day.

## The short version

> A website and an Android app talk to one Python server. The server keeps the
> library in Cloudflare: **D1** (a database) knows which books, chapters and users
> exist, and **R2** (file storage) holds the chapter text, covers and recorded audio.
> The AI analysis is made **ahead of time on the owner's Mac**, then copied into a
> **SQLite file on the server's own disk**. Recaps and character lists only read that
> file. Chat combines that file with the real chapter text and sends a small
> selection to Gemini. Audio is made live, made on the phone, or recorded in advance.

```mermaid
flowchart LR
    Web["Website (Netlify)"] --> API
    App["Flutter app<br/>+ Kokoro voice on the phone"] --> API
    subgraph VM["One Google Cloud server"]
        API["Python API (FastAPI)<br/>behind Caddy (HTTPS)"]
        AI[("ai.sqlite<br/>analysis, search index,<br/>saved answers, quotas")]
        API <--> AI
    end
    API <--> D1[("Cloudflare D1<br/>users, books, chapter list,<br/>reading position")]
    API <--> R2[("Cloudflare R2<br/>chapter text, covers,<br/>recorded audio")]
    API --> TTS["Microsoft voices<br/>(edge-tts)"]
    API --> Gemini["Gemini API<br/>(chat only)"]
```

The website and app never talk to D1, R2 or Gemini directly. Everything goes through the API, which checks who is asking.

## 1. The three places data lives

| Place | What it is | What is in it |
|---|---|---|
| **D1** | Cloudflare's relational database | Accounts, books, chapter list (title, number, *where the text file is*), reading position, saved passages, feedback |
| **R2** | Cloudflare's file storage | Chapter text (`novels/<book>/chapter_<n>.txt.gz`), covers, recorded audio, and the analysis export files |
| **`ai.sqlite`** | One file on the server's disk | Analysis, chat search index, saved chat answers, daily question counts, AI spending |

**D1 is the catalogue, R2 is the shelves, `ai.sqlite` is the study notes.**

## 2. Uploading a book

```mermaid
flowchart LR
    E["EPUB"] --> P["Server splits it into<br/>chapters and paragraphs"]
    P --> T["Text of each chapter → R2"]
    P --> M["Book and chapter rows → D1"]
    P --> C["Cover → R2"]
```

1. The server reads the EPUB in a separate process, one book at a time.
2. Each chapter's text is compressed and saved in R2. D1 gets a row with its title and the path to that file.
3. The book appears in the library only once every chapter is stored. If a step fails, it is removed again.

To open a chapter, the server looks up the path in D1, then reads the text from R2.

**Uploading does not analyse the book.** It can be read, listened to and asked about, but has no recap or character list until someone runs the analysis.

## 3. Analysing a book

This happens **before** anyone asks anything, and **not on the server**. Scripts on the owner's Mac give the chapters to an AI model (Claude or Gemini command-line tools; some older books used a model on rented or free GPUs).

For each chapter the AI produces:

| Result | Used for |
|---|---|
| Chapter summary | Recap, chat |
| Short summaries of each section | "So far in this chapter", without spoiling the rest |
| Characters: names, role, facts | Character list, chat |
| Who says each spoken line | Chat, and choosing voices for recorded audio |
| Mood, and how lines are delivered | Recorded audio |

Some long books also get summaries over about 10 chapters and over whole parts, plus how each main character changed. Chat uses these for questions like "tell me the story so far".

## 4. How the SQL file gets onto the server

**The analysis is not in D1, and nothing syncs by itself.** It is moved by hand, with two scripts:

```mermaid
flowchart TD
    A["Step 1: Export chapter text<br/>from D1 + R2 to the Mac"] --> B["2. AI analyses it on the Mac"]
    B --> C["Step 3: Import into the Mac's<br/>local/ai.sqlite"]
    C --> D["Step 4: export_ai_db.py builds a small<br/>SQLite file, uploads it to R2"]
    D --> E["Step 5: merge_ai_db.py, run on the server,<br/>downloads it from R2 and checks it"]
    E --> F[("Step 6: Merged into the live<br/>/data/ai/ai.sqlite")]
```

**R2 is only the delivery van.** The export sits there as an ordinary file under `private/ai-analysis/`. The server doesn't query it there; it copies the rows into its own file.

- **Is it safe to merge?** Each chapter carries a fingerprint of the text that was analysed. If the stored text is different, that chapter is skipped, because "who says paragraph 12" would point at the wrong line.
- **What changes?** Only the books in the export. Their saved chat answers are cleared so old answers don't linger. Question counts are not touched. No restart is needed.

### Your questions, answered

| Question | Answer |
|---|---|
| Where does the SQL file come from? | The server creates it empty. The merge script fills in the analysis; the server adds the search index, saved answers and quotas while running. |
| If I add analysis in Cloudflare, does it sync? | **No.** Putting a file in R2 does nothing until the merge script is run. Rows added to D1 are ignored. |
| Is the SQL file stored in R2 or D1? | Neither. The live file is on the server's disk. R2 keeps the export files it was filled from. |
| Why not just use D1? | An earlier version did, and D1 may still hold old, unused AI rows. A local file needs no network trip per lookup and doesn't use D1's limits. |
| Does it survive a new deployment? | Yes, it's on a Docker volume. `docker compose down -v` would delete it. |
| What if the server's disk is lost? | The analysis can be merged again from R2 or the Mac. The search index rebuilds itself. Question counts, saved answers and spending records would be lost. The backup copies on the server are on the same disk, so they don't help here. |

The code can also analyse chapters automatically as people read. **That is switched off in production** (`AI_RUN_JOBS=false`).

## 5. Recap and character list

No AI runs here, so they cost nothing per use.

1. D1 says where the listener is.
2. `ai.sqlite` gives the summaries of up to 3 earlier chapters, plus the finished sections of the current one. The character list uses only chapters before the current one.

No analysis means no recap or characters. The app and website then simply show nothing.

## 6. Chat ("Ask the book")

**Chat does not use only the SQL file.** It uses all three stores:

| From | It takes |
|---|---|
| D1 | The listener's position, their plan, and where chapter files are |
| R2 | The real text: the last ~500 words heard, and the passages that match the question |
| `ai.sqlite` | Summaries, characters, who is speaking, and the search index |

```mermaid
flowchart TD
    Q["Question"] --> P["D1: where is this listener?"]
    P --> G{"Simple 'who is X?'<br/>already in the notes?"}
    G -- yes --> A["Answer at once, no AI"]
    G -- no --> C{"Same question asked<br/>at the same place before?"}
    C -- yes --> A
    C -- no --> L{"Questions left today?"}
    L -- no --> S["'Pro, coming soon' message"]
    L -- yes --> R["Find matching passages<br/>in the search index"]
    R --> B["Add real text from R2 and<br/>summaries + characters from ai.sqlite"]
    B --> M["Gemini writes the answer"]
    M --> K["Save the answer in ai.sqlite"]
```

- **Search index:** the first question on a book makes the server read its chapters from R2 (up to the latest 80) and index them in `ai.sqlite`. It is a **keyword** search. Search by meaning exists in the code but is off.
- **No spoilers:** the server never sends Gemini anything past the listener's saved position, unless they switch spoilers on. This doesn't depend on the AI behaving.
- **Book not analysed?** Chat still works from the text alone, but with no summaries or character notes.
- **Only a selection is sent**, never the whole book. That keeps it cheap and quick.
- **Limits:** 5 free questions a day per user, 3 a minute per user, 14 a minute for everyone. Notes-only and repeated answers don't count.
- **Model:** `gemini-3.5-flash-lite`. It is a setting, so it can be changed without changing code.

## 7. Audio: three kinds

| | Live online | On the phone | Recorded in advance |
|---|---|---|---|
| **Made by** | Microsoft voices, through `edge-tts` on our server | Kokoro, inside the app | A larger voice model on Kaggle GPUs |
| **When** | As you listen | As you listen | Earlier, once |
| **Stored** | Not on the server | Temporarily on the phone | R2, one file per paragraph |
| **Voices** | Narrator + dialogue | Narrator + dialogue | A full cast |
| **Internet** | Needed | Not needed for the voice | Needed |
| **Works in** | Website and app | App only | Website and app |
| **Covers** | Any book | Any English book | Selected chapters (14 books have some) |

**Which one plays?**
- **Website:** recorded audio if the chapter has a complete set, otherwise live.
- **App, by default:** Kokoro once it is installed, live until then. Recorded audio plays only if the user chooses it; chapters without it use one of the other two.
- **Hindi:** live or recorded only, because the app's Kokoro model is English.

**Good to know**
- Kokoro is about 300 MB. The app downloads it by itself on Wi-Fi.
- "Download chapter" in the app saves **text only**. Kokoro then reads it aloud, so fully offline listening needs both.
- Recorded audio is streamed through our server, not straight from R2. Each chapter has a `manifest.json` listing its files; it is uploaded last, so a half-uploaded chapter is never played.

## 8. One example, start to finish

1. You upload a book. Text goes to R2, the chapter list to D1. You can listen straight away with live audio or Kokoro.
2. Later, the owner analyses it on the Mac, exports it to R2 and merges it on the server. Recaps and characters now appear.
3. You listen to chapter 12. Your position is saved in D1.
4. You ask "Why did she leave?" The server finds your position, searches chapters 1–12 up to your paragraph, adds the notes, and asks Gemini.
5. If chapter 13 was recorded in advance, the website plays the full-cast version. The app does too, if you chose recorded audio.

## 9. Common mix-ups

| It's easy to think | In fact |
|---|---|
| Chat asks an AI that has read the book | It gets a few passages and notes for each question |
| Uploading starts the analysis | Analysis is a separate, manual step |
| Gemini writes the recaps when you open them | They were written earlier and are only looked up |
| Analysis lives in Cloudflare | Only its export files do; the live copy is on the server |
| Live audio is saved for next time | The server makes it again for each request |

## 10. Where to look in the code

| Topic | File |
|---|---|
| Upload and storage | `app/api/epub.py`, `app/services/epub_parser.py`, `app/services/novel_store.py` |
| Which database is used | `app/core/d1_client.py` (`get_d1_client`, `get_ai_db`) |
| R2 files | `app/services/cloudflare_service.py` |
| Analysis | `app/services/ai/insights.py`, `arcs.py`; runners in `scripts/ai_eval/` |
| Moving analysis to the server | `scripts/ai_db/`, steps in [AI_DATABASE.md](AI_DATABASE.md) |
| Recap, characters, chat | `app/api/ai.py`, `app/services/ai/ask.py` |
| Live audio | `app/api/tts.py` |
| Recorded audio | `app/api/student_audio.py` ("student" is an old name) |
| App voices (Flutter repo) | `lib/providers/tts_engine_provider.dart`, `lib/services/audio_cache_manager.dart` |
