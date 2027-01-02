# echo: everything for the slides (Deep Learning and Speech Recognition)

This doc holds all slide content for the project: a project overview, the Deep Learning deck (Part A) and the Speech Recognition deck (Part B). `[fill]` means we do not have it yet. `[check]` means the number was on a slide but its run is not in this repo, so a team member has to confirm it from their own output before the presentation. **Never fill either with invented data.**

**Decided on 2026-12-17:** this doc covers the whole project, so the DL deck is back in (Part A). This replaces "The DL slides are left out" below.

## Project overview

| | |
|---|---|
| What | echo, a zero-shot AI voice cloner. Record 20–30 s of your voice, type English text, hear it in your own voice. No training per person |
| Courses | Deep Learning and Speech Recognition, class LD01, Group 5, team of 5 |
| Who it is for | Lecturers who make recorded lectures. Example person: Bu Rina (an assumption until the interviews are done, see Part B 02) |
| Flow in the app | 1. Read a passage aloud; Whisper follows the words live and checks that you read it (the SR part). 2. Type up to 500 characters of English. 3. Listen, compare with your own voice, download WAV or MP3 |
| DL part | Our own GAN voice converter (echo-v0 to echo-v3), trained on LibriTTS |
| SR part | Live speech recognition with Whisper small.en and Silero VAD, measured on LibriSpeech |
| Hardware | One laptop, RTX 4060 8 GB. One job at a time. Nothing goes to an outside service |
| Privacy | The voice sample is deleted after the job. Only metrics and ratings are kept |
| Repo | github.com/anandiooo/u-echo-SR_DL-AOL |

**Models in the app** (`models/registry.py`, details in `MODEL_INTEGRATION.md`):

| Model | Ours? | Note |
|---|---|---|
| Qwen3-TTS 0.6B | No, ready-made | Reads the text itself |
| Qwen3-TTS 1.7B | No, ready-made | Same, larger |
| kNN-VC | No, ready-made | Voice converter, comparison |
| echo-v0 to echo-v3 | **Yes** | Voice converters; Kokoro reads the text first. **echo-v3 is the default** since 2026-12-30 |

The brief wants the app to run the model we trained. echo-v3 is the default for that reason, although the ready-made models copy voices better. **Never present Qwen3-TTS or kNN-VC scores as ours.**

---

# Part A: Deep Learning deck (14 slides, Indonesian)

Corrections made on 2026-12-17 against the deck the team had:
- Sample length is **20–30 s**, not 30–60 s (slides 1, 3, 12). The app was changed in commit 6f9d14d.
- Slide 5 title: "The Four Version of Models" → "The Four Versions of Our Model".
- Slide 10: also say echo-v3 beat echo-v2 by +3.8 points (95% interval +0.8 to +7.7), the one comparison in the training notebook.
- Slide 11: echo-v3 similarity by ResNet is **0,28** (4 of 15 pairs closer), measured again after the generator fix of 2026-12-13. The 0,25 was from before.
- Slide 12: the demo starts with reading the passage, which is the SR part.
- Slide 13: say which model is the app's default.

Sources: `MODEL_INTEGRATION.md`, `experiments.json`, the training notebook `models/archive/echo-v2andv3/notebooks/run_colab.ipynb` (not in git). Numbers marked `[check]` are not in any of these.

### A1 · Cover
**echo: Voice-clone GAN**
Ketik teks, dengar dengan suaramu sendiri.
Cukup rekaman 20–30 detik, tanpa training ulang untuk setiap orang.
Visual: suara TTS → suaramu
LD01 (Group 5) – Deep Learning

### A2 · Problem
**Voice-over manual menghabiskan waktu dosen.**
- Illustrative persona: Bu Rina, 38, dosen kelas internasional, ±20 video/semester
- 10 jam untuk menyiapkan 1 jam kuliah online*
- "Capek kalau setiap penjelasan di video harus saya voice-over sendiri."
- Tiap materi baru atau yang berubah berarti rekam, ulang kalau salah, edit, lalu upload. Padahal mahasiswa lebih nyaman dengar suara dosennya sendiri.
- What Bu Rina needs: narasi cukup diketik, lalu dibacakan dengan suaranya sendiri.

*Kenny & Fluck (2017), survei >2.000 akademisi Australia. Persona ilustratif.

### A3 · Research Question
**Apa yang ingin kami buktikan.**
Bisakah model GAN ringan mengubah suara TTS mendekati suara siapa pun dari satu rekaman pendek, tanpa training ulang per orang?

Success criteria:
- Zero-shot: tanpa training per orang
- Win rate ≥ 80%: hasil lebih dekat ke target dibanding TTS awal
- WER ≈ TTS: kata tetap jelas dikenali

Klip referensi: uji utama 5–10 detik · uji ResNet: sumber ±5, target 5–15 detik · aplikasi 20–30 detik

### A4 · Solution: How echo Works
**Pipeline echo-v2 & echo-v3: Kokoro membacakan teks, generator kami mengganti suaranya.**
- Your text → Kokoro (text-to-speech, a standard voice)
  - → XLS-R, layer 15: what is said (1024 values)
  - → pYIN: pitch, voiced or not (2 values)
- Your recording → ECAPA: who is speaking (192 values)
- Semua → Generator (echo-v2 or echo-v3, trained by us as a GAN, 30,000 steps) → 80 mel → HiFi-GAN (vocoder) → AI voice
- ResNet speaker model: the judge. SECS = how alike the two voices are. Not used to train our models.

Kuning = dilatih sendiri; lainnya model siap pakai (Kokoro, XLS-R, pYIN, ECAPA, HiFi-GAN). Ritme & aksen mengikuti Kokoro. ResNet hanya juri, tidak dipakai saat training.

### A5 · The Four Versions of Our Model
**Satu desain generator, beda cara mendengar dan cara melatih.**
- What echo-v0 and echo-v1 listen with: HuBERT layer 9 (what is said, 768 per frame) + our voice encoder (who is speaking, 512 values)
  - echo-v0: 40 epochs rebuilding, 20 more with a voice loss
  - echo-v1: same recipe, only 3,200 steps on a CPU
- What echo-v2 and echo-v3 listen with: XLS-R layer 15 (what is said, 1024 per frame) + ECAPA (who is speaking, 192 values)
  - echo-v2: matched pairs, 30,000 steps, GAN weight 0.125
  - echo-v3: same as echo-v2, but GAN weight 1.0
- Generator: same design for all, own weights for each

Semua versi: generator 8 blok AdaIN (±2 M parameter) + HiFi-GAN. Encoder suara v0/v1 meniru XTTS (cosine 0,66 `[check]`). echo-v3 = echo-v2 + satu perubahan (GAN weight), jadi perbandingannya adil.

### A6 · Training: Matched Pairs
**echo-v2 & v3 belajar mengubah Kokoro jadi speaker asli.**
- Real recording of one speaker → its transcript → Kokoro reads it aloud (same sentence)
- Kokoro → XLS-R (what is said) → DTW: line up in time dengan XLS-R dari real recording (real content)
- Pick one: Kokoro or real → what is said
- pYIN → pitch of the real recording
- Another recording, same speaker → ECAPA → voice embedding (who is speaking)
- → Generator learns to make the real spectrogram
- Discriminator: real or generated? (all, low, middle, high bands)
- Rebuild losses: mel, cepstral, change over time, bands, voiced

Speaker notes (from `MODEL_INTEGRATION.md`): pairs are dropped if one is over 1.5 times as long as the other or among the 5% that line up worst. Loss weights: mel 10, cepstral 5, change over time 2, feature matching 2, bands 1, voiced 0.5, adversarial 0.125 (v2) or 1.0 (v3). AdamW, batch 32, 2 s pieces, seed 42. echo-v3 trained 203 minutes on Colab.

### A7 · Generator Architecture
**Suara target mengarahkan setiap blok lewat AdaIN.**
- Content 1024 (v0, v1: 768) → content bottleneck, down to 128, normalized
- Pitch 2 per frame → pitch encoder, 2 to 64
- Join: 128 + 64 = 192
- Voice 192 (v0, v1: 512) → voice MLP to 192 → the voice steers every block
- → 8 generator blocks (dilation 1 2 4 1 1 2 4 1, AdaIN adds the voice) → Mel head (1×1 conv, 192 to 80 mel bands)
- Inside one generator block: in → depthwise conv (kernel 7, dilated) → AdaIN (scale and shift by voice) → gated conv (1×1, tanh × sigmoid) → 1×1 conv → + → out
- Shortcut: the input is added back

### A8 · Dataset & Split
**13 speaker uji tidak pernah didengar saat training.**
- 239 speaker LibriTTS (1 titik = 1 speaker)
- 213 training (7.836 klip) · 13 validasi (332 klip) · 13 uji (416 klip)
- LibriTTS train-clean-100, total 8.584 klip bahasa Inggris
- 93,5% pasangan TTS–asli lolos filter durasi & DTW (7.330 dari 7.836, tangkapan layar tim 12 Desember)

### A9 · Training Performance
**Semua model konvergen, tapi hanya echo-v3 yang seimbang.**
- Chart Training mel loss (lower is better): v1 0,208 · v2 0,285 · v3 0,312
- Chart Discriminator dominance (lower is balanced): v2 0,898 · v1 0,51 · v3 0,093

| Model | Training | Hasil |
|---|---|---|
| echo-v0 | 40 + 20 epoch | val loss 0,550 |
| echo-v1 | 30k step, tanpa pairs | mel 0,208, D 0,51 |
| echo-v2 | 30k step, pairs, GAN 0,125 | mel 0,285, D 0,898 |
| echo-v3 | 30k step, pairs, GAN 1,0 | mel 0,312, D 0,093 |

D = dominasi discriminator. Kurva echo-v0 tidak tersedia (resep per epoch), hanya val loss akhir. Tidak terlihat overfit: WavLM-SV di speaker uji 0,894 (batas atas 0,946).

**To check before presenting:** "echo-v1: 30k step, tanpa pairs" disagrees with `MODEL_INTEGRATION.md`, which says echo-v1 trained only 3,200 steps on a CPU (as slide A5 says), and "30k step, tanpa pairs" is how it describes `step2`. Confirm which run the v1 numbers (mel 0,208, D 0,51) come from and fix the label. The D values and the mel 0,285 are `[check]`; echo-v3's mel 0,312 matches the notebook log (0,3124 at step 30,000). The notebook's `d` column ends at 0,847 for echo-v3, so say how "dominance" was computed.

### A10 · Results
**126 dari 130 kalimat bergerak mendekati suara target.**

Win rate on 13 unseen speakers (higher is better, target 80%):

| | Win rate |
|---|---|
| Raw TTS | 0% |
| echo-v0 | 70% `[check]` |
| echo-v1 | 7,7% `[check]` |
| echo-v2 | 93,1% |
| echo-v3 | **96,9%** |
| kNN-VC (siap pakai, bukan milik kami) | 100% `[check]` |

- echo-v3: 126 dari 130 kalimat lebih dekat ke target
- +3,8 poin dari echo-v2 (CI 95% +0,8 s.d. +7,7, berbeda nyata)
- +26,9 poin dari echo-v0 (CI 95% +12,3 s.d. +42,3) `[check]`
- Error: 4 kegagalan semua dari 1 speaker (587) `[check]`
- WER 1,0% hanya karena "10" vs "ten" `[check]` the reason
- Juri WavLM-SV, 130 trial. Kemiripan per juri lain: slide Trade-off.

### A11 · Trade-off & Limitations
**echo-v3 paling jelas, tapi suaranya belum cukup mirip.**

| | Win rate | WER | Similarity (ResNet) |
|---|---|---|---|
| echo-v3 (our GAN) | 96,9% | 1,0% | 0,28 |
| kNN-VC (non-GAN, siap pakai) | 100% `[check]` | 6,4% `[check]` | 0,61 |

Limitations:
- Similarity: ResNet 0,28 vs kNN-VC 0,61 (dua klip asli satu orang: 0,64); di aplikasi 0,04–0,13 `[check]`
- Indonesian: win rate 0,8%, WER 18,9% `[check]`; latihan hanya Kokoro EN
- Noise: ketahanan echo-v3 belum diukur
- Ethics & License: izin pemilik suara, label AI; MMS-TTS non-komersial

Win rate & WER: 130 trial (WavLM-SV, Whisper). Similarity: juri ResNet, 15 pasangan uji yang sama (echo-v3 lebih dekat ke target di 4 dari 15). Bahasa Indonesia diuji dengan echo-v2.

### A12 · Live Demo
**Kita coba langsung di web echo.**
Scenario: Bu Rina merevisi satu kalimat di video kuliahnya, tanpa rekam ulang.
1. Record voice: baca teks yang tersedia, 20–30 detik. Kata-kata muncul selagi ia membaca (speech recognition).
2. Type the revised sentence: bahasa Inggris, maks. 500 karakter
3. Listen & download: bandingkan dengan suara asli (WAV/MP3)

Say which model the demo uses. The default is echo-v3, ours. If you also show Qwen3-TTS, say it is ready-made.

### A13 · Conclusion
**echo-v3 adalah model terbaik yang kami latih.**
Tercapai:
- ✓ Zero-shot, tanpa training per orang
- ✓ Win rate ≥ 80% → 96,9%
- ✓ Kejelasan setara TTS → WER 1,0%

Belum tercapai:
- ✕ Suara benar-benar mirip pemiliknya
- ✕ Berhasil di Bahasa Indonesia

github.com/anandiooo/u-echo-SR_DL-AOL (scan untuk repo GitHub)

### A14 · Thank you
echo: Thank you. Ada pertanyaan?
github.com/anandiooo/u-echo-SR_DL-AOL (scan untuk repo GitHub)

---

# Part B: Speech Recognition deck

Written on 2026-12-14 against the course's final project form (not in git). All numbers come from `eval/results/librispeech/`.

**Changed later on 2026-12-14:** the live transcript page is gone. The same speech recognition now follows the user while they read the passage in step 1. The measurements below are still valid, because the recogniser did not change. 

**Decided on 2026-12-15:**
- The research question combines the old one and the new one (see 03).
- Step 1 showing the newest words and the delay counts as real-time transcription.
- ~~The deck has only the SR slides. The DL slides are left out.~~ Replaced on 2026-12-17: the DL deck is Part A of this doc.
- The slides are in Indonesian. This doc stays in English.
- The user-testing date stays a placeholder: `[fill]`.

## Status

| # | Item | Status | What is left for the team |
|---|---|---|---|
| 1 | ASR feature in the app | **Done** | Try it with a real microphone |
| 2 | WER/CER per condition (slide 12) | **Partly** | Baseline and two comparisons are done. Noise at SNR 10 dB is measured (WER 7.12%), so the form's need for one harder condition is met. noise5, noise0, fast150 and phone are not run yet. Command at the bottom |
| 3 | Latency, RTF, partial transcripts (slide 13) | **Done** | Optional: `check_server.py` for a longer real-time check |
| 4 | Transcript examples (slide 14) | **Done** for clean speech | Add examples from your own speakers |
| 5 | User testing, 5 or more people (slide 15) | **Not started** (date: [fill]) | Only you can do this: `USER_TESTING.md` |
| 6 | Architecture with ASR | **Done** | Put `diagrams/follow-along.svg` on a slide |
| 7 | Implementation | **Done** | |
| 8 | Discussion | **Half** | Add what users said |
| 9 | AI usage declaration | **Text ready** | Fill the `[fill]` cells in `AI_USAGE_LOG.md`: how *you* checked each output |
| 10 | Research question and conclusion | **Draft ready** | Finish the conclusion after the user test |
| 11 | Proof that the user is real | **Not started** | Interview questions are in `USER_TESTING.md` |

## 02 Problem (item 11)
Keep the slide, and add one line of proof: "We talked to [fill] lecturers. They make [fill] videos per semester and spend [fill] minutes on the voice of each one." Say clearly that Bu Rina is an example person based on them. Until the interviews are done, she is an assumption, and the form does not accept that.

## 03 Research question (item 10)
> **Can a speech recognition model that runs on one laptop turn a lecturer's speech into text while they talk, accurately and quickly enough to follow them as they read a passage and to tell whether they are reading it?**
>
> Slide (Indonesian): **Dapatkah model speech recognition yang berjalan di satu laptop mengubah ucapan dosen menjadi teks secara real-time, cukup akurat dan cepat untuk mengikuti dosen saat membaca sebuah teks dan memastikan bahwa ia benar-benar membacanya?**

1. How accurate is it, and what makes it worse? (WER, CER)
2. How fast do words appear? (delay, real-time factor)
3. Can it tell reading from other speech, and does that help lecturers make a good recording? (user test)

Link to the voice cloner: a good voice sample is the first step. The check catches people who stop early or say something else before they wait for a result.

## System architecture (item 6)
![Following the reading](diagrams/follow-along.svg)

Microphone → WebSocket → 16 kHz → Silero VAD → Whisper small.en every 0.5 s → compare two passes → line up with the passage → words light up while talking. Nothing goes to an outside service.

Be ready to explain:
- **Why not record first?** The form does not count that as real-time. We transcribe during speech.
- **Whisper is not a streaming model. How is it live?** We run it again on the sentence so far. Words that two passes in a row agree on are settled.
- **Why does it not get slower in long sentences?** Whisper continues after the settled words instead of writing them again. Before this change the delay grew from about 0.6 to 2.0 s within one 11-second clip (tried with base.en). After it, the delay stayed around 0.65 s.
- **Why a last pass?** It sees the whole sentence, so it can repair early mistakes and punctuation.

## Implementation (item 7)

| Part | What we use |
|---|---|
| Hardware | Laptop with NVIDIA RTX 4060 (8 GB), Windows 11 |
| Speech recognition | Whisper small.en with Hugging Face Transformers 5.15, PyTorch 2.11 (CUDA 12.8), half precision |
| Finding speech | Silero VAD 6.3 |
| Server | Python 3.12, FastAPI, WebSocket, PyAV for resampling |
| Web app | React 19, TypeScript, Vite, AudioWorklet for the microphone |
| Evaluation | jiwer 4.0 (WER, CER), wav2vec 2.0 for the time of each word |

## 12 Experiment results (item 2)
**Data:** LibriSpeech test-clean, 40 clips from 40 speakers, 7.1 minutes, 1,039 words. Clips were picked at random with a fixed seed. **Method:** every clip goes through the same code as the app, in pieces of 0.1 s. Before scoring, both texts get Whisper's normal rules: lower case, no punctuation, numbers as digits.

WER = (S + D + I) / N.

| Condition | S | D | I | WER | 95% interval | CER |
|---|---|---|---|---|---|---|
| **Baseline: clean, live, small.en** | 21 | 3 | 5 | **2.79%** | 1.45–4.39 | 0.96% |
| Whole clip at once, not live | 20 | 3 | 3 | 2.50% | 1.30–3.95 | 0.85% |
| Smaller model, base.en, live | 31 | 4 | 6 | 3.95% | 2.21–6.18 | 1.20% |
| People talking, 10 dB | | | | [fill] | | |
| People talking, 5 dB and 0 dB | | | | [fill] | | |
| 1.5 times faster speech | | | | [fill] | | |
| Phone quality, 8 kHz | | | | [fill] | | |
| Our own speakers, Indonesian accent, technical words | | | | [fill] | | |

**What it says**
- Live costs little accuracy here: 29 errors against 26 when Whisper hears the whole clip at once.
- small.en made fewer errors than base.en (29 against 41), but the intervals overlap, so 40 clips do not prove it is better.
- Speakers differ a lot: 27 of 40 had no errors, and the worst had 25%.

**Limits:** audiobook readers, mostly native English, short clips. Whisper may have seen LibriSpeech-like audio in training. Real lecturers will probably score worse, so the last row matters most.

## 13 Latency (item 3)

| | small.en (ours) | base.en |
|---|---|---|
| Update delay, median / p95 | **0.69 s / 0.89 s** | 0.61 s / 0.76 s |
| From the end of a word until it stays on screen, median / p95 | **0.37 s / 2.46 s** | 0.31 s / 2.00 s |
| Real-time factor (RTF) | **0.36** | 0.23 |
| Settled words that still changed in the next update | 0.6% | 0.7% |
| Pale words that changed in the next update | 15.3% | 16.2% |

- **Update delay** is how long the oldest sound in an update waited. About 0.5 s of it is waiting for enough new sound.
- **RTF 0.36** means 1 s of speech takes 0.36 s of work, so it keeps up.
- The 2.46 s are words that Whisper corrected later.
- The clock was simulated, with the real computing time of every pass. Network and screen time are not included. In one real-time test in Chrome, with a fake microphone playing a 13-second clip, the app itself showed a median of 0.77 s.

## 14 Transcript examples (item 4)
Real output, clean speech.

| Reference | Whisper wrote | Label | Pattern |
|---|---|---|---|
| saint **aignan** and **villeroy** took their leave | saint **enyan** and **vilaroi** took their leave | S, S | Names |
| the stool **phronsie** and all | the stool **fronzie** and all | S | Names |
| the **neo platonists** are only interesting | the **neoplatonists** are only interesting | S + D | Compound word, not a real mistake |
| my ale **i drink** this to your health | my ale **i would drink** this to your health | I | Added a likely word |
| my steel **would** sense **or changes right** | my steel sense **or change is right** | D, S, I | Old English |
| enjoy the **grand** feast … this **conquerin kingdoms** is hard work | enjoy the **great** feast … this **conquering kingdom** is hard work | S, S, S | Dialect, made standard |
| an **intrenchment** | an **entrenchment** | S | Old spelling, not a real mistake |
| adventure went down to the wall street office | adventure went down to the wall street office | Correct | |

**Pattern:** most mistakes are names, old spellings and unusual grammar. Whisper writes what is *likely*, which sounds right but can be wrong. For following the passage this matters little: it has no names, and a few wrong words do not change the result.

## 15 User testing (item 5)
[fill] Use the kit in `USER_TESTING.md`. Show all five rows of scores, then the problems.

## Discussion (item 8)

| | What we measured | What users said |
|---|---|---|
| **Strengths** | 2.79% WER on clean speech. Words follow in under a second. Runs locally, sound is never saved | [fill] |
| **Weaknesses** | Names and unusual words. Pale words change 15% of the time. Differences between speakers | [fill] |
| **Limits** | English only, one person at a time, one fixed passage, needs an NVIDIA GPU. The first start can take half a minute | [fill] |
| **Improvements** | Test Indonesian accents and adjust. Say which sentence was skipped | [fill] |

For each user problem, write: what they said → what we measured → what it means.

## AI usage declaration (item 9)
> I acknowledge that AI tools were used during the development of this project. I have disclosed the relevant AI tools and their purposes in the AI Usage Log. I remain responsible for the correctness of the application, experimental results, analysis, user testing, and conclusions presented in this report.

| Tool | Purpose | Used for | How we checked it |
|---|---|---|---|
| Claude Code | Programming | Following the reading: streaming, VAD, Whisper, comparing with the passage | [fill, for example: tested with our own voices on date] |
| Claude Code | Experiments | Evaluation code, running it, first analysis | [fill, for example: counted S/D/I by hand for some clips] |
| Claude Code | Writing | First draft of these slides | [fill] |

AI mistakes worth telling: its first streaming version got slower during long sentences, and its first delay measure counted correct words as late. Both showed up in testing and were fixed.

## 18 Conclusion (item 10)
> On clean English speech, yes: the speech recognition had a WER of 2.79% and an update delay of 0.69 s (median) on one laptop, with no outside service. Live transcription was nearly as accurate as giving Whisper the whole clip. Names and unusual words are the main weakness. How much noise, fast speech and accents hurt: [fill]. Whether it tells reading from other speech with real people, and helps lecturers: [fill after the user test].

## Commands

```powershell
conda activate echo-env
pip install -r eval\requirements.txt

# The conditions that are still missing (about 3 minutes each)
python eval\asr_eval.py --limit 40 --only noise10 noise5 noise0 fast150 phone

# All 120 clips, all conditions (an hour or more)
python eval\asr_eval.py

# Through the real API, with the API running
python eval\check_server.py
```

The clips are in `data/asr-test/` on this computer, not in git. `eval/prepare_librispeech.py` says how to make them again.
