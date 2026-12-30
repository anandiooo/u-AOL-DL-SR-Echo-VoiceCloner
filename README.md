# echo

**Record your voice once, type a sentence, and hear it back in your own voice.**

echo is a zero-shot voice cloner that runs on your own computer. It needs 20 to 30 seconds of someone's speech, and no training on that person.

It is made for lecturers who narrate their own videos. Every new or changed topic normally means recording, redoing mistakes, editing and uploading again. With echo, they type the narration instead.

> **Status:** the default model, echo-v3, is trained by us. Its words are clear, but it does not sound very close to the speaker yet. The ready-made models in the list copy voices better.

[Features](#features) · [Quick start](#quick-start) · [Other ways to run it](#other-ways-to-run-it) · [How it works](#how-it-works) · [Models](#models) · [Results](#results) · [Development](#development) · [Documentation](#documentation)

## Features

- **Guided recording.** Live speech recognition lights up each word as you read, and warns you if you read something else.
- **Record or upload.** Use the browser, or a WAV, MP3 or M4A file. Length and background noise are checked first.
- **Seven voice models.** Four are ours and three are ready-made, so you can compare them on the same text.
- **Real progress.** See each stage while it runs, and cancel at any time.
- **Results you can check.** Play, rate and download the audio, see its scores, or add noise to test a model.
- **Works offline.** After one download, no internet is needed.

## Quick start

The commands are for Windows PowerShell. You need [Miniconda](https://docs.conda.io/), [Node.js](https://nodejs.org/) 22.12 or newer, and Git. An NVIDIA GPU with 8 GB of memory is recommended, and Qwen3-TTS needs one.

**1. Install (once)**

```powershell
git clone https://github.com/anandiooo/echo-monorepo.git
cd echo-monorepo

conda create -n echo-env python=3.12
conda activate echo-env
pip install -r api\requirements.txt

cd web
npm install
cd ..
```

**2. Add our model weights**

They are too large for git, so ask the maintainers. Put `final.pt` in `models/echo-v0/` to `models/echo-v3/`. echo-v0 and echo-v1 also need `speaker_encoder.pt`. Without the weights, choose Qwen3-TTS or kNN-VC in the app.

**3. Start the API and the web app**, each in its own terminal, from the project folder

```powershell
# Terminal 1
conda activate echo-env
cd api
python -m uvicorn main:app --reload
```

```powershell
# Terminal 2
cd web
npm run dev
```

Open <http://localhost:5173> and allow the microphone. The API docs are at <http://localhost:8000/docs>.

The first start downloads Whisper (about 1 GB). The first generation downloads the other ready-made models (about 3 GB, plus 4.5 GB for Qwen3-TTS 1.7B).

## Other ways to run it

| Goal | Command | Open |
|---|---|---|
| Use it without internet | `python api\prepare_offline.py`, once while online | Same as above |
| Use a phone on the same Wi-Fi | `npm run dev:lan` in `web/`, instead of `npm run dev` | The `https://…:5174` address it prints |
| Serve the production build | `npm run build` in `web/`, then `.\deploy\start-nginx.ps1` | <http://localhost:8080> |
| Share it online | `.\deploy\start-tunnel.ps1`, with nginx running | The public address it prints |

- The API must be running whenever you use the app.
- **Offline:** the script downloads every model and tests it without a connection. Restart the API when it says "Ready". To go online again, delete `models/pretrained/offline-ready`.
- **Phone:** accept the certificate warning once. Browsers only allow the microphone over HTTPS or on localhost.
- **nginx:** install it once and set the project path in `deploy/nginx.conf`. The [deployment guide](deploy/README.md) shows how, and covers the login, rate limits and a fixed address.
- **Online:** the login is off by default, so anyone with the link can use your GPU. Close the tunnel when you are done.

### Troubleshooting

| Problem | Fix |
|---|---|
| "We can't reach echo" | The API is not running. Start it and look at its terminal. |
| A model fails to load | Check that its weights are in the right folder, or choose another model. |
| "SoX could not be found" | Harmless. Ignore it. |
| PowerShell blocks a script | `powershell -ExecutionPolicy Bypass -File .\deploy\start-nginx.ps1` |

## How it works

![The browser sends a recording and text to FastAPI, which queues a job for one GPU worker](docs/diagrams/system.svg)

**While you record,** the browser streams the microphone over a WebSocket. Silero VAD finds the speech, Whisper small.en transcribes it about every half second, and the web app matches the words with the passage.

**When you generate,** the API starts a background job and the web app follows its four stages:

1. **Listening:** load and resample the recording.
2. **Fingerprint:** turn the voice into a speaker embedding.
3. **Writing:** create a mel-spectrogram in that voice. Our models and kNN-VC change the voice of Kokoro, a ready-made TTS that reads the text first. Qwen3-TTS reads the text itself.
4. **Sound:** a vocoder turns the spectrogram into audio, which is then scored.

Jobs run one at a time, with one voice model in memory, so everything fits on an 8 GB GPU.

**Built with** React, TypeScript, Vite and Tailwind CSS (web), FastAPI and SQLite (API), and PyTorch (models).

## Models

| Model | Type | Notes |
|---|---|---|
| echo-v3 (default) | Ours | Same as echo-v2, with a stronger GAN loss |
| echo-v2 | Ours | XLS-R and ECAPA-TDNN, trained on matched pairs of TTS and real speech |
| echo-v1 | Ours | Same design as echo-v0, trained for only 3,200 steps |
| echo-v0 | Ours | Our baseline, with HuBERT and our own voice encoder |
| Qwen3-TTS 0.6B and 1.7B | Ready-made | Reads the text itself and copies voices well, but slower |
| kNN-VC | Ready-made | Fast and copies voices well, but gets more words wrong |

Our models were trained with the code in [voice-over-gan](https://github.com/reygish/voice-over-gan). To add a model, follow [Model integration](docs/MODEL_INTEGRATION.md).

## Results

All numbers come from real runs. The tests are small, so read them with their limits.

| What | Result | Test |
|---|---|---|
| Speech recognition, clean speech | 2.79% word error rate | 40 LibriSpeech clips, live mode |
| Speech recognition, babble noise at 10 dB | 7.12% word error rate | The same clips |
| Delay of the live words | 0.69 s (median) | The same clips, clean speech, RTX 4060 Laptop |
| echo-v3, closer to the target voice than to the TTS voice | 126 of 130 results | 13 speakers it never heard, scored by WavLM |
| echo-v3, similarity to the target voice | 0.36, where two clips of the same person score 0.64 | 25 results, scored by ResNet |

Details, comparisons and limits are in [Model integration](docs/MODEL_INTEGRATION.md). The raw results are in [`eval/results/`](eval/results).

## Project structure

```
api/      FastAPI server, job queue and audio pipeline
web/      React app: pages, components and design tokens
models/   Voice models, speech recognition, and the list the app offers
eval/     Experiments and their results
deploy/   nginx config and scripts for demos
docs/     Product, architecture, design and model guides
```

## Development

```powershell
# Web, in web/
npm run lint       # ESLint and Prettier
npm run build      # type check and production build

# Python, in the project folder
python -m ruff check .

# Speech recognition experiments
pip install -r eval\requirements.txt
python eval\asr_eval.py
```

`eval/prepare_librispeech.py` explains how to get the test clips. Commit messages start with a type: `feat:`, `fix:`, `docs:`, `chore:`, `refactor:` or `test:`.

## Documentation

| Document | What's inside |
|---|---|
| [Product brief](docs/PRODUCT.md) | Problem, users, user flow and scope |
| [Architecture](docs/ARCHITECTURE.md) | System design and API contract |
| [Model integration](docs/MODEL_INTEGRATION.md) | Models, training, scores and how to add one |
| [Design system](docs/DESIGN.md) | Colours, type, components and layout |
| [Deployment](deploy/README.md) | nginx, public access, security and troubleshooting |
| [User testing](docs/USER_TESTING.md) | Tasks and questions for a user test |
| [AI usage log](docs/AI_USAGE_LOG.md) | Where AI tools helped |

## Privacy and responsible use

- **Only clone a voice with that person's permission.**
- Recordings are deleted when their job ends, or after about 30 minutes if they are not used.
- Generated audio and voice embeddings are kept for about 30 minutes. Only scores, timings and ratings are stored.
- The words heard while you record are never saved.
- The app labels its results as AI-generated.
