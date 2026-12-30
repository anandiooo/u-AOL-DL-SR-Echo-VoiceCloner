"""Validation loss of echo-v2 and echo-v3, which their training code did not measure.

Each model rebuilds the mel spectrogram of real clips (at most the first 344 frames) with the
voice of another clip of the same speaker, as in the real-speech half of training. This is done
for the 332 validation clips and for as many random training clips. A much higher loss on the
validation speakers, whom the models never heard, would mean overfitting.

mel_loss is the weighted mel L1 of training (losses.py), so the training clips can be compared with
the training log. Only the final checkpoints were kept: one point per model, not a curve.

python eval/validation_loss.py <splits.json of the voice-over-gan repository> <folder for audio>
"""

import csv
import io
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from models.echo.model import (  # noqa: E402
    HOP,
    MELS,
    N_FFT,
    RATE,
    EchoModel,
    _trim,
)

DATA = "datasets/mythicinfinity/libritts_r/data/train.clean.100"
OUT = ROOT / "eval" / "results" / "validation"
FRAMES, TRAIN_CLIPS, SEED = 344, 332, 42


def cepstrum(mel: np.ndarray) -> np.ndarray:
    """Coefficients 1 to 13, as in the team's metrics.py."""
    n, k = np.arange(MELS), np.arange(1, 14)[:, None]
    return (np.cos(math.pi / MELS * (n + 0.5) * k) * math.sqrt(2 / MELS)) @ mel


def mcd(a: np.ndarray, b: np.ndarray) -> float:
    """The scale of the team's validation: their formula has the factor of 2 twice."""
    distance = ((cepstrum(a) - cepstrum(b)) ** 2).sum(0)
    return float((10 * math.sqrt(2) / math.log(10) * np.sqrt(2 * distance + 1e-8)).mean())


def weighted_loss(out: np.ndarray, real: np.ndarray, raw: np.ndarray, voiced: np.ndarray) -> float:
    """weighted_mel_l1 in losses.py. out and real are normalised, raw is not."""
    frame = np.where(voiced > 0.5, 1.5, np.where(raw.mean(0) <= -9.5, 0.3, 1.0))
    band = np.repeat([1.4, 1.1, 1.0], [24, 32, 24])
    weight = band[:, None] * frame[None]
    return float((np.abs(out - real) * weight).sum() / weight.sum())


def download(names: set[str], extra: list[str], folder: Path) -> None:
    """All clips in names, and those of extra that are in the same files."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    folder.mkdir(parents=True, exist_ok=True)
    files = sorted(HfFileSystem().glob(DATA + "/*.parquet"))

    def ids(path: str) -> list[tuple[str, int, list[str]]]:
        with HfFileSystem().open(path) as file:
            table = pq.ParquetFile(file)
            return [
                (path, g, table.read_row_group(g, columns=["id"])["id"].to_pylist())
                for g in range(table.num_row_groups)
            ]

    with ThreadPoolExecutor(8) as pool:
        groups = [g for part in pool.map(ids, files) for g in part]
    needed = [g for g in groups if names & set(g[2])]
    print(len(groups), "row groups,", len(needed), "with the clips", flush=True)
    wanted = names | set(extra)

    def save(job) -> None:
        path, group, inside = job
        take = [i for i, name in enumerate(inside) if name in wanted]
        if all((folder / f"{inside[i]}.wav").exists() for i in take):
            return
        with HfFileSystem().open(path) as file:
            rows = pq.ParquetFile(file).read_row_group(group, columns=["id", "audio"]).take(take)
        for row in rows.to_pylist():
            (folder / f"{row['id']}.wav").write_bytes(row["audio"]["bytes"])

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, needed))


def prepare(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trimmed audio, log-mel and pitch."""
    data, rate = sf.read(io.BytesIO(path.read_bytes()), dtype="float32")
    wav = _trim(librosa.resample(data, orig_sr=rate, target_sr=RATE))
    mel = librosa.feature.melspectrogram(
        y=wav, sr=RATE, n_fft=N_FFT, hop_length=HOP, n_mels=MELS, fmax=8000, power=1.0
    )
    mel = np.log(np.clip(mel, 1e-5, None)).astype(np.float32)
    pitch = EchoModel._pitch(wav, mel.shape[1]).cpu().numpy()
    return wav, mel, pitch


@torch.inference_mode()
def score(model, clips: dict, names: list[str], voice_of: dict[str, str]) -> list[tuple]:
    voices, rows = {}, []
    for name in names:
        other = voice_of[name]
        if other not in voices:
            voices[other] = torch.tensor(model.embed(clips[other][0]))[None].to(model.mean.device)
        wav, mel, pitch = clips[name]
        content = model._content(torch.tensor(wav, device=model.mean.device), mel.shape[1])
        pitch = torch.tensor(pitch, device=model.mean.device)
        out = model.generator(content[..., :FRAMES], pitch[..., :FRAMES], voices[other])[0]
        raw = mel[:, :FRAMES]
        real = (torch.tensor(raw, device=out.device) - model.mean) / model.std
        voiced = pitch[0, 1, :FRAMES].cpu().numpy()
        loss = weighted_loss(out.cpu().numpy(), real.cpu().numpy(), raw, voiced)
        out = (out * model.std + model.mean).cpu().numpy()
        rows.append((name, loss, float(np.abs(out - raw).mean()), mcd(out, raw)))
    return rows


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    splits = json.loads(Path(sys.argv[1]).read_text())
    folder = Path(sys.argv[2])
    group = {split: [x.split("/")[-1] for x in splits[split]] for split in ("train", "val")}
    rng = np.random.default_rng(SEED)
    if not folder.exists() or len(list(folder.glob("*.wav"))) < 400:
        download(set(group["val"]), group["train"], folder)
        have = {p.stem for p in folder.glob("*.wav")}
        if len(have & set(group["train"])) < TRAIN_CLIPS:
            more = rng.permutation([n for n in group["train"] if n not in have])[:TRAIN_CLIPS]
            download(set(more), [], folder)
    have = {p.stem for p in folder.glob("*.wav")}
    names = {"val": [n for n in group["val"] if n in have]}
    names["train"] = sorted(
        rng.permutation(sorted(have & set(group["train"])))[:TRAIN_CLIPS].tolist()
    )
    voice_of, used = {}, set()
    for part in names.values():
        speakers = defaultdict(list)
        for name in part:
            speakers[name.split("_")[0]].append(name)
        for name in part:
            others = [n for n in speakers[name.split("_")[0]] if n != name] or [name]
            voice_of[name] = str(rng.choice(others))
        used |= set(part)
        print(len(part), "clips,", len(speakers), "speakers", flush=True)
    order = sorted(used)
    with ProcessPoolExecutor(8) as pool:
        files = [folder / f"{n}.wav" for n in order]
        clips = dict(zip(order, pool.map(prepare, files, chunksize=8), strict=True))
    print("prepared", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    summary, table = {}, []
    for name in ("echo-v2", "echo-v3"):
        model = EchoModel(name)
        summary[name] = {}
        for split, part in names.items():
            rows = score(model, clips, part, voice_of)
            table += [(name, split, *r) for r in rows]
            loss, l1, db = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
            summary[name][split] = {
                "clips": len(rows),
                "mel_loss": round(float(loss.mean()), 4),
                "mel_l1": round(float(l1.mean()), 4),
                "mcd_db": round(float(db.mean()), 3),
            }
        print(name, summary[name], flush=True)
        del model
        torch.cuda.empty_cache()
    with open(OUT / "clips.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "split", "clip", "mel_loss", "mel_l1", "mcd_db"))
        writer.writerows((*r[:3], round(r[3], 4), round(r[4], 4), round(r[5], 3)) for r in table)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
