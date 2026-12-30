"""ResNet similarity of the 15 test pairs on the saved training output of echo-v0 and echo-v1.

Both folders hold the same 15 pairs of real recordings (source speaker to target speaker).

python eval/conversion_pairs.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "api"), str(ROOT)]
import config  # noqa: E402, F401  sets up the offline model files
from models import common  # noqa: E402

FOLDERS = {"echo-v0": "eval_stage2", "echo-v1": "eval_stage2_final"}


def voice(path: Path) -> np.ndarray:
    wav, rate = sf.read(path, dtype="float32")
    v = common.voiceprint(wav, rate)
    return v / np.linalg.norm(v)


if __name__ == "__main__":
    results = {}
    for model, folder in FOLDERS.items():
        rows = []
        for path in sorted((ROOT / "models/archive" / model / folder).glob("*_converted.wav")):
            pair = path.name.removesuffix("_converted.wav")
            made, target, source = (
                voice(path.with_name(f"{pair}_{x}.wav")) for x in ("converted", "target", "source")
            )
            rows.append((float(made @ target), float(made @ source)))
        to_target, to_source = np.array(rows).T
        results[model] = {
            "pairs": len(rows),
            "to_target": round(float(to_target.mean()), 4),
            "to_source": round(float(to_source.mean()), 4),
            "closer_to_target": int((to_target > to_source).sum()),
        }
    out = ROOT / "eval/results/conversion-pairs.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(results)
