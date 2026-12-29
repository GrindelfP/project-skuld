"""Pass a common mass and positive Q = -PP to one saved direct model."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from utils.paths import get_mirror_path
from model import load, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mass", type=float, help="common mass in [0.27,0.33]")
    parser.add_argument("q", type=float, help="positive -PP in [0.395,0.585]")
    parser.add_argument(
        "--seed", type=int, default=1163, help="saved model seed (first by default)"
    )
    args = parser.parse_args()
    weights = load(get_mirror_path(__file__, "results") / f"full-{args.seed}.npz")
    result = predict([args.mass, args.q], weights)[0]
    print(json.dumps({f"I_{j}": v for j, v in enumerate(result, 1)}, indent=2))


if __name__ == "__main__":
    main()
