"""Export text and image requests from evaluation/manifest.json for System One and Kev."""
import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laya_multimodal.models.base import Agent
from laya_multimodal.evaluation.evaluator import file_fingerprint
from laya_multimodal.evaluation.native_benchmarks import (
    evaluation_file_identity, load_benchmark_suites, verify_benchmark_suite,
)
from laya_multimodal.decisions.image_assets import MAX_IMAGE_BYTES, MAX_IMAGE_SIDE, MIN_IMAGE_SIDE, bind_image_references
from laya_multimodal.decisions.systemone import MAX_CHOICE_OPTIONS, MODEL_ALIAS, validate_systemone_request
from laya_multimodal.data import BOX_EDGES, normalize_record, target_from_expected
from scripts.multimodal.prepare_dataset import systemone_question


@dataclass(frozen=True)
class ImageFile:
    path: str
    resized: tuple
    size: tuple
    offset: tuple
    adapted: bool = False

    def box(self, bounds):
        w, h = self.resized
        W, H = self.size
        x, y = self.offset
        l, t, r, b = bounds
        return [(l * w + x) / W, (t * h + y) / H, (r * w + x) / W, (b * h + y) / H]


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip() and not line.lstrip().startswith("#"):
                yield json.loads(line)


def write_record(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


@lru_cache(maxsize=None)
def prepare_image(path, directory):
    with Image.open(path) as image:
        if getattr(image, "is_animated", False):
            raise ValueError("image is animated")
        if (image.format in {"PNG", "JPEG"} and MIN_IMAGE_SIDE <= min(image.size)
                and max(image.size) <= MAX_IMAGE_SIDE and path.stat().st_size <= MAX_IMAGE_BYTES):
            return ImageFile(os.path.relpath(path, directory.parent / "systemone"), image.size, image.size, (0, 0))

        scale = min(MAX_IMAGE_SIDE / max(image.size), max(1., MIN_IMAGE_SIDE / min(image.size)))
        resized = tuple(max(1, min(MAX_IMAGE_SIDE, round(side * scale))) for side in image.size)
        size = tuple(max(MIN_IMAGE_SIDE, side) for side in resized)
        offset = tuple((canvas - side) // 2 for canvas, side in zip(size, resized))
        filename = hashlib.sha256(str(path).encode()).hexdigest() + ".png"
        if not (directory / filename).exists():
            pixels = image.convert("RGB")
            if pixels.size != resized:
                pixels = pixels.resize(resized, Image.Resampling.LANCZOS)
            if size != resized:
                canvas = Image.new("RGB", size)
                canvas.paste(pixels, offset)
                pixels = canvas
            pixels.save(directory / filename, format="PNG")
    return ImageFile("../media/" + filename, resized, size, offset, True)


def systemone_record(row, suite, source_dir, media_dir, model):
    request = {**row["request"], "model": model}
    normalized = normalize_record(row, source_dir, verify_media=False)
    questions = validate_systemone_request(request)
    result = {**row, "suite": suite, "request": request}
    if "assets" not in request:
        return result, 0

    # Asset names can occur in instructions or criteria as well as state.
    # 图片引用也可能出现在题干和选项中，不能将图片统一移到输入开头。
    prepared = {}
    media_files = result["media_files"] = {}
    assets = request["assets"] = {}
    for ref, asset in row["request"]["assets"].items():
        path = Path(normalized["_image_assets"][ref]).resolve(strict=True)
        media = prepared[ref] = prepare_image(path, media_dir)
        part = asset["part"]
        assets[ref] = {"type": "image", "part": part}
        media_files[part] = media.path
    sizes = [3 * image.size[0] * image.size[1] for image in prepared.values()]
    bind_image_references(request["state"], questions, prepared, sizes, resolve_boxes=True)
    expected = result.get("expected", {})
    labelled_boxes = {qid: answer for qid, answer in expected.items()
                      if isinstance(answer, dict) and answer.get("type") == "box" and answer.get("box") is not None}
    if ("grounding" in row or labelled_boxes) and any(media.size != media.resized for media in prepared.values()):
        if len(prepared) != 1:
            raise ValueError("grounding with padding needs a single image")
        media = next(iter(prepared.values()))
        if "ignored_boxes" in row:
            result["ignored_boxes"] = [media.box(box) for box in row["ignored_boxes"]]
        if "grounding" in row:
            result["grounding"] = dict(row["grounding"])
            for key in ("boxes", "ignored"):
                if key in result["grounding"]:
                    result["grounding"][key] = [media.box(box) for box in result["grounding"][key]]
        if labelled_boxes:
            result["expected"] = {**expected}
            for qid, answer in labelled_boxes.items():
                bounds = media.box([answer["box"][edge] for edge in BOX_EDGES])
                result["expected"][qid] = {**answer, "box": dict(zip(BOX_EDGES, bounds, strict=True))}
    return result, sum(media.adapted for media in prepared.values())


def kev_record(record):
    request = record["request"]
    if "assets" in request:
        return None
    questions = {}
    labels = record.get("expected", {})
    for qid, question in request["questions"].items():
        kind = question["type"]
        if kind not in ("choice", "noul", "score") or qid not in labels:
            return None
        target = target_from_expected(Agent._to_internal(question), labels[qid])
        if max(target) != 1.:
            return None
        index = target.index(1.)
        label = (list(question["criteria"])[index] if kind == "choice" else
                 bool(index) if kind == "noul" else index)
        questions[qid] = {**question, "label": label, "src": record.get("benchmark_task") or record["suite"]}
    return {"state": request["state"], "questions": questions,
            "_meta": {"id": record["id"], "group_id": record.get("group", record["id"]),
                      "source": record["suite"], "variant": "clean"}}


def build(source, stage, model, *, include_optional=False):
    manifest = source / "manifest.json"
    selected = load_benchmark_suites(manifest, include_optional=include_optional)
    for name in ("systemone", "kev", "media"):
        (stage / name).mkdir()
    suites, total = {}, Counter()
    for suite, spec in selected.items():
        data = spec.path
        identity = verify_benchmark_suite(spec)
        systemone, kev = stage / "systemone" / (suite + ".jsonl"), stage / "kev" / (suite + ".jsonl")
        count = Counter()
        with systemone.open("w", encoding="utf-8") as wire, kev.open("w", encoding="utf-8") as text:
            for row in jsonl(data):
                request = row["request"]
                count["source_records"] += 1
                if "audio" in request or "video" in request:
                    count["native_audio_video"] += 1
                    continue
                questions = request["questions"].values()
                if any(q["type"] == "choice" and len(q["criteria"]) > MAX_CHOICE_OPTIONS for q in questions):
                    count["outside_systemone_choice_limit"] += 1
                    continue
                if "image" in request or not all(map(systemone_question, questions)):
                    count["outside_systemone_question_schema"] += 1
                    continue
                row.setdefault("id", f"{suite}:{count['source_records']}")
                record, adapted = systemone_record(row, suite, data.parent, stage / "media", model)
                write_record(wire, record)
                count["systemone_image" if "media_files" in record else "systemone_text"] += 1
                count["adapted_image_references"] += adapted
                compat = kev_record(record)
                if compat is not None:
                    write_record(text, compat)
                    count["kev_text"] += 1
                elif "media_files" not in record:
                    count["text_without_hard_label"] += 1
        paths = {}
        for name, path in (("systemone", systemone), ("kev", kev)):
            if path.stat().st_size:
                paths[name] = {"path": str(path.relative_to(stage)), "sha256": file_fingerprint(path)}
            else:
                path.unlink()
        if evaluation_file_identity(data) != identity:
            raise ValueError("suite changed during export: " + suite)
        if spec.records is not None and count["source_records"] != spec.records:
            raise ValueError("unexpected source record count: " + suite)
        suites[suite] = {"counts": dict(count), "files": paths}
        total.update(count)
        print(suite, dict(count), flush=True)
    return {"status": "ready", "source_manifest": str(manifest),
            "source_manifest_sha256": file_fingerprint(manifest), "model": model,
            "counts": dict(total), "adapted_image_files": len(list((stage / "media").glob("*.png"))),
            "suites": suites}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to the dataset's evaluation/ directory")
    parser.add_argument("--include-optional", action="store_true", help="Include opt-in suites")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ALIAS)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.out.resolve()
    if output.exists():
        parser.error("--out must name a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".systemone-") as tmp:
        # Staging next to the final directory keeps relative links to original images valid.
        # 临时目录与目标目录同级，发布后指向源图片的相对路径仍然有效。
        stage = Path(tmp)
        report = build(source, stage, args.model, include_optional=args.include_optional)
        (stage / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    main()
