"""Automatic quality check of random clips from the training data (LibriTTS-R, train-clean-100).

Whisper small.en writes down each clip, and the result is compared with the transcript of the
dataset. Also counts clipped samples. This does not replace listening to the clips.
The audio is read from https://huggingface.co/datasets/mythicinfinity/libritts_r

python eval/dataset_check.py <splits.json of the voice-over-gan repository>
"""

import csv
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
import jiwer  # noqa: E402
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
from asr_eval import OUT, normal  # noqa: E402
from huggingface_hub import HfFileSystem  # noqa: E402

from models import asr  # noqa: E402

DATA = "datasets/mythicinfinity/libritts_r/data/train.clean.100"
GROUPS, PER_GROUP, SEED = 25, 4, 42


def group_clips(job) -> list[dict]:
    path, group, used, seed = job
    with HfFileSystem().open(path) as file:
        table = pq.ParquetFile(file)
        ids = table.read_row_group(group, columns=["id"])["id"].to_pylist()
        fits = [i for i, name in enumerate(ids) if name in used]
        picks = np.random.default_rng(seed).permutation(fits)[:PER_GROUP]
        rows = table.read_row_group(group).take(sorted(picks)) if len(picks) else None
    return rows.to_pylist() if rows else []


if __name__ == "__main__":
    used = set(json.dumps(json.loads(Path(sys.argv[1]).read_text())).replace('"', " ").split())
    used = {Path(x.strip(",[]{}:")).stem for x in used}
    files = sorted(HfFileSystem().glob(DATA + "/*.parquet"))
    groups = []
    for path in files:
        with HfFileSystem().open(path) as file:
            groups += [(path, g) for g in range(pq.ParquetFile(file).num_row_groups)]
    rng = np.random.default_rng(SEED)
    picks = rng.permutation(len(groups))[:GROUPS]
    jobs = [(*groups[i], used, int(i)) for i in picks]
    with ThreadPoolExecutor(6) as pool:
        clips = [c for part in pool.map(group_clips, jobs) for c in part]
    print(len(groups), "row groups;", len(clips), "clips", flush=True)
    rows = []
    for c in clips:
        wav, rate = sf.read(io.BytesIO(c["audio"]["bytes"]), dtype="float32")
        heard = asr.transcribe(librosa.resample(wav, orig_sr=rate, target_sr=asr.RATE))
        truth = normal(c["text_normalized"])
        m = jiwer.process_words(truth, normal(heard) or " ")
        rows.append(
            {
                "clip": c["id"],
                "speaker": c["speaker_id"],
                "seconds": round(wav.size / rate, 2),
                "words": len(truth.split()),
                "errors": m.substitutions + m.deletions + m.insertions,
                "clipped_percent": round(100 * float(np.mean(np.abs(wav) >= 0.999)), 4),
                "reference": truth,
                "whisper": normal(heard),
            }
        )
    folder = OUT / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "clips.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "clips": len(rows),
        "speakers": len({r["speaker"] for r in rows}),
        "words": sum(r["words"] for r in rows),
        "wer_percent": round(
            100 * sum(r["errors"] for r in rows) / sum(r["words"] for r in rows), 2
        ),
        "clips_without_errors": sum(r["errors"] == 0 for r in rows),
        "worst_clip_wer_percent": round(max(100 * r["errors"] / r["words"] for r in rows), 1),
        "clips_with_clipping": sum(r["clipped_percent"] > 0 for r in rows),
    }
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
