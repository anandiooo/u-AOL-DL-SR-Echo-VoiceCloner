"""How echo-v3 copes with short and noisy voice samples, and the GPU memory it needs.

Speakers: LibriSpeech test-clean (https://www.openslr.org/12), none of them used in training.
Noise: a real cafe recording, PCAFETER from DEMAND (https://zenodo.org/records/1227121).

Per speaker, three recordings are held out. Echo-v3 reads their words in the voice of a sample
made from other recordings, and the result is compared with the real one:
- SECS: cosine similarity by the app's judge (ResNet).
- MCD: the app's measure, in dB.
Every condition gets the same text and the same Kokoro speech, so only the sample differs.
phone_line is a simulated telephone call (8 kHz, 8-bit mu-law), not a real phone microphone.

python eval/robustness.py <LibriSpeech/test-clean> <PCAFETER/ch01.wav>
python eval/robustness.py <LibriSpeech/test-clean> <PCAFETER/ch01.wav> phone_line  # adds one
"""

import csv
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "api"), str(ROOT)]
from asr_eval import phone_line  # noqa: E402

import config  # noqa: E402, F401  (offline mode, before the models are imported)
import mcd  # noqa: E402
from models import asr, common, registry  # noqa: E402
from models.echo.model import HOP, RATE, _trim  # noqa: E402

OUT = ROOT / "eval" / "results" / "robustness"
SAMPLE_S, SHORT_S, SNR_DB, SENTENCES = 30, 5, 10, 3
HELD_OUT_S = (5, 12)
CONDITIONS = ("clean_30s", "clean_5s", "cafe_10db", "phone_line")


def read(path: Path) -> np.ndarray:
    wav, rate = sf.read(path, dtype="float32")
    return librosa.resample(wav, orig_sr=rate, target_sr=RATE)


def speakers(corpus: Path):
    """Per speaker: a 30 s sample, and held-out recordings with their words."""
    for folder in sorted(corpus.iterdir(), key=lambda p: int(p.name)):
        words = {}
        for file in folder.rglob("*.trans.txt"):
            for line in file.read_text().splitlines():
                name, text = line.split(" ", 1)
                words[file.parent / f"{name}.flac"] = text
        clips = sorted(words)
        np.random.default_rng(int(folder.name)).shuffle(clips)
        fits = [c for c in clips if HELD_OUT_S[0] <= sf.info(c).duration <= HELD_OUT_S[1]]
        held = fits[:SENTENCES]
        rest = [c for c in clips if c not in held]
        if len(held) < SENTENCES or sum(sf.info(c).duration for c in rest) < SAMPLE_S:
            print("skipped", folder.name)
            continue
        parts, size = [], 0
        for clip in rest:
            parts.append(read(clip))
            size += parts[-1].size
            if size >= SAMPLE_S * RATE:
                break
        sample = np.concatenate(parts)[: SAMPLE_S * RATE]
        yield folder.name, sample, [(c.stem, words[c].capitalize() + ".", read(c)) for c in held]


def mix(sample: np.ndarray, noise: np.ndarray, seed: int) -> np.ndarray:
    start = np.random.default_rng(seed).integers(0, noise.size - sample.size)
    part = noise[start : start + sample.size]
    return sample + part * np.sqrt(np.mean(sample**2) / np.mean(part**2) / 10 ** (SNR_DB / 10))


def telephone(sample: np.ndarray) -> np.ndarray:
    wav = phone_line(librosa.resample(sample, orig_sr=RATE, target_sr=asr.RATE))
    return librosa.resample(wav, orig_sr=asr.RATE, target_sr=RATE)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


@torch.inference_mode()
def score(model, corpus: Path, noise: np.ndarray, only: tuple[str, ...]) -> list[dict]:
    rows = []
    for speaker, sample, held in speakers(corpus):
        samples = {
            "clean_30s": sample,
            "clean_5s": sample[: SHORT_S * RATE],
            "cafe_10db": mix(sample, noise, int(speaker)),
            "phone_line": telephone(sample),
        }
        voices = {
            name: model.embed(wav.astype(np.float32))
            for name, wav in samples.items()
            if name in only
        }
        for clip, text, real in held:
            # The steps of EchoModel.generate_mel, with the parts that do not depend on the voice
            # done once.
            speech = _trim(common.speak(text, RATE, lambda p: None).cpu().numpy())
            frames = 1 + speech.size // HOP
            pitch = model._pitch(speech, frames)
            content = model._content(torch.tensor(speech, device=common.DEVICE), frames)
            target = model.voiceprint(real)
            for name in only:
                voice = torch.tensor(voices[name], device=common.DEVICE)[None]
                mel = model.generator(content, pitch, voice)[0] * model.std + model.mean
                wav = model.vocode(mel)
                rows.append(
                    {
                        "speaker": speaker,
                        "clip": clip,
                        "condition": name,
                        "secs": round(cosine(model.voiceprint(wav), target), 4),
                        "mcd": round(mcd.distortion(real, wav, RATE), 3),
                    }
                )
    return rows


def summary(rows: list[dict]) -> dict:
    """Means, and the difference from the clean 30 s sample with a 95% interval over speakers."""
    out = {}
    ids = sorted({r["speaker"] for r in rows})
    picks = np.random.default_rng(0).integers(0, len(ids), (10000, len(ids)))
    for metric in ("secs", "mcd"):
        by = {
            c: np.array(
                [
                    np.mean([r[metric] for r in rows if r["speaker"] == s and r["condition"] == c])
                    for s in ids
                ]
            )
            for c in CONDITIONS
        }
        for c in CONDITIONS:
            diff = by[c] - by["clean_30s"]
            low, high = np.percentile(diff[picks].mean(1), [2.5, 97.5])
            out.setdefault(c, {})[metric] = {
                "mean": round(float(by[c].mean()), 3),
                "minus_clean_30s": round(float(diff.mean()), 3),
                "low": round(float(low), 3),
                "high": round(float(high), 3),
            }
    return {"speakers": len(ids), "results": len(rows), "conditions": out}


def memory(model, sample: np.ndarray) -> dict:
    """One job as in the app: 500 characters, SECS and MCD included."""
    torch.cuda.reset_peak_memory_stats()
    sentence = "Welcome back to the course. Today we look at how a computer learns from examples. "
    text = (sentence * 7)[: config.MAX_TEXT_CHARS]
    wav = model.vocode(model.generate_mel(text, model.embed(sample), lambda p: None))
    model.voiceprint(wav)
    mcd.measure(model, sample, 0, lambda p: None)
    gb = 1024**3
    return {
        "allocated_gb": round(torch.cuda.max_memory_allocated() / gb, 2),
        "reserved_gb": round(torch.cuda.max_memory_reserved() / gb, 2),
        "gpu": torch.cuda.get_device_name(0),
    }


if __name__ == "__main__":
    corpus, cafe = Path(sys.argv[1]), read(Path(sys.argv[2]))
    started = time.time()
    model = registry.get("echo-v3")
    print("loaded", round(time.time() - started), "s", flush=True)
    peak = memory(model, next(speakers(corpus))[1])
    print(peak, flush=True)
    only = tuple(sys.argv[3:]) or CONDITIONS
    rows = score(model, corpus, cafe, only)
    OUT.mkdir(parents=True, exist_ok=True)
    if only != CONDITIONS:  # keep the other conditions of an earlier run
        with open(OUT / "echo-v3.csv", newline="") as file:
            old = [r for r in csv.DictReader(file) if r["condition"] not in only]
        rows += [{**r, "secs": float(r["secs"]), "mcd": float(r["mcd"])} for r in old]
    with open(OUT / "echo-v3.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"model": "echo-v3", "gpu_memory_peak": peak, **summary(rows)}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1), round(time.time() - started), "s")
