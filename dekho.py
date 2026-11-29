"""Run or benchmark the published Dekho UI models on local icon crops."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

from PIL import Image

REVISION = "v1.0.0"
MODELS = {
    "clip": ("dekho-ui-clip", ("dekho_ui_clip.safetensors", "dekho_ui_clip_text_vectors.safetensors")),
    "small": ("dekho-ui-classify-small", ("dekho-ui-classify-small.safetensors",)),
    "medium": ("dekho-ui-classify-medium", ("dekho-ui-classify-medium.safetensors",)),
}


def load_model(name, release_dir):
    slug, weights = MODELS[name]
    if release_dir is None:
        from huggingface_hub import snapshot_download

        release_dir = snapshot_download(
            f"shikhar-cs-eng/{slug}",
            revision=REVISION,
            allow_patterns=[*weights, "labels.json", "preprocessing.json", "LICENSE"],
        )
    release_dir = Path(release_dir)
    for filename in (*weights, "labels.json", "preprocessing.json"):
        if not (release_dir / filename).is_file():
            raise FileNotFoundError(f"Missing {filename} in the selected {name} bundle: {release_dir}")
    if name == "clip":
        from dekho_ui_clip import DekhoClip

        return DekhoClip(release_dir)
    from dekho_ui_classify import DekhoUIClassifier

    return DekhoUIClassifier(release_dir)


def read_manifest(path):
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON") from error
        image = row.get("image") if isinstance(row, dict) else None
        labels = row.get("labels") if isinstance(row, dict) else None
        if (
            not isinstance(image, str)
            or not image.strip()
            or not isinstance(labels, list)
            or not labels
            or not all(isinstance(label, str) and label.strip() for label in labels)
        ):
            raise ValueError(f"{path}:{line_number}: expected an image path and at least one label")
        rows.append((path.parent / image, {label.strip().casefold() for label in labels}))
    if not rows:
        raise ValueError(f"No crops in {path}")
    return rows


def benchmark(model, rows, warmup):
    ranks = (1, 2, 5)
    hits = dict.fromkeys(ranks, 0)
    catalog = {label.strip().casefold() for label in model.labels}
    covered = 0
    latencies = []
    if warmup:
        with Image.open(rows[0][0]) as first:
            first.load()
            for _ in range(warmup):
                model.predict(first, top_k=ranks[-1])

    for path, accepted in rows:
        with Image.open(path) as image:
            image.load()
            started = perf_counter()
            predictions = model.predict(image, top_k=ranks[-1])
            latencies.append((perf_counter() - started) * 1000)

        if accepted.isdisjoint(catalog):
            continue
        covered += 1
        labels = [label.strip().casefold() for label, _ in predictions]
        for rank in ranks:
            hits[rank] += int(not accepted.isdisjoint(labels[:rank]))

    return {
        "crops": len(rows),
        "covered_crops": covered,
        "warmup_calls": warmup,
        "batch_size": 1,
        "latency_ms": {
            "mean": mean(latencies),
            "p95": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        },
        "recall": {rank: hits[rank] / covered if covered else None for rank in ranks},
        "hits": hits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="Label a single icon crop")
    predict.add_argument("image", type=Path)
    predict.add_argument("--top-k", type=int, default=5)
    benchmark_command = commands.add_parser("benchmark", help="Measure CPU latency and recall on labeled crops")
    benchmark_command.add_argument("manifest", type=Path)
    benchmark_command.add_argument("--warmup", type=int, default=16)
    for command in (predict, benchmark_command):
        command.add_argument("--model", choices=MODELS, default="small")
        command.add_argument("--release-dir", type=Path, help="Use an already downloaded model folder")
        command.add_argument("--threads", type=int, default=4, help="PyTorch CPU thread count")

    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.command == "predict" and args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if args.command == "benchmark" and args.warmup < 0:
        parser.error("--warmup must be at least 0")
    if args.command == "benchmark":
        rows = read_manifest(args.manifest)
    elif not args.image.is_file():
        parser.error(f"crop not found: {args.image}")

    import torch

    torch.set_num_threads(args.threads)
    model = load_model(args.model, args.release_dir)
    if args.command == "predict":
        with Image.open(args.image) as image:
            for label, score in model.predict(image, top_k=args.top_k):
                print(f"{score:.4f}\t{label}")
    else:
        result = benchmark(model, rows, args.warmup)
        result.update(model=args.model, revision=REVISION if args.release_dir is None else None, cpu_threads=args.threads)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
