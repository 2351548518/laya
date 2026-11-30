"""Run the recorded documentation inputs with a local native checkpoint."""

import argparse
import json
from pathlib import Path

from laya_multimodal import MultimodalAgent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local directory with multimodal_config.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("cases", nargs="+", choices=("billing", "coffee", "video", "audio"))
    args = parser.parse_args()

    directory = Path(__file__).resolve().parent
    requests = json.loads((directory / "requests.json").read_text(encoding="utf-8"))
    agent = MultimodalAgent(args.model, device=args.device)
    results = {}
    for name in args.cases:
        request = requests[name]
        state = request["state"]
        if isinstance(state, dict):
            state = dict(state)
            for kind in ("image", "video", "audio"):
                if kind in state:
                    state[kind] = str(directory / state[kind])
        result = agent.predict(state, request["questions"])
        results[name] = {key: result[key] for key in ("modality", "answers", "usage")}
        if name == "video":
            results[name]["video"] = {
                key: result["media"]["video"][key] for key in ("duration_seconds", "frame_times")
            }
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
