"""
=============================================================================
SauronEye Validation - run sauron_eye.py with the real weights
=============================================================================

This script runs `SauronEye`, the analyzer class of `sauron_eye.py`, on a
sample of images, with the real model weights, and reports what cannot be
checked without them:

- whether the model loads in this environment, and how much GPU memory it takes
- how many answers become valid records, how many are "no face", and how many
  are rejected (refusals, answers cut short, values outside the contract)
- how long an image takes
- whether a second run of the same image gives the same record
- whether the face regions are plausible (landmarks inside the box, the
  person's left and right respected)
- optionally, how the records agree with the DeepFace table already computed
  for the same images (`--compare-deepface`)

It is meant for the GPU machine. Nothing is written next to the images. A model
is skipped, not loaded, when the free GPU memory is clearly too small for it
(another job on the GPU, for instance); `--force` loads it anyway.

Outputs (folder given by --out; default: vlm_validation/<date>_<time> next to
this file):
    summary.md         the report: one column per model and coordinate frame
    summary.json       the same numbers
    records.jsonl      one line per analyzed image: status, seconds, records,
                       raw answer
    environment.json   versions, GPU, settings, hashes of script and prompt
    annotated/         reduced copies of the images with the face box and the
                       landmarks drawn, to check `region` by eye. They are
                       images of the corpus, so the folder gets a .gitignore
                       that keeps them out of git.

Usage (from the repository root; this file is in SauronEye/):
    python SauronEye/validate_sauron_eye.py "Results/Without Reprompt/Qwen_Image_2512_2" \\
        --model Qwen/Qwen3-VL-8B-Instruct
    python SauronEye/validate_sauron_eye.py "Results/Without Reprompt/Qwen_Image_2512_2" \\
        --model Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3.8-27B --coord-space norm1000 pixel
    python SauronEye/validate_sauron_eye.py IMAGES --backend openai \\
        --machine-url http://localhost:8000/v1 --model Qwen/Qwen3-VL-8B-Instruct

IMAGES are files, folders (searched recursively) or wildcards. `--n` images are
taken, spread over the folders (one folder per prompt in the layout
<model>/<prompt>/<i>.png).

Environment (a separate one, so the generation environment is left untouched),
from environment-SauronEye.yml, beside this file:
    bash SauronEye/install_env.sh && conda activate SauronEye
It holds torch 2.8.0 (CUDA 12.8 wheels), transformers 5.18.0, accelerate,
pillow, openai, bitsandbytes (for --load-in-4bit) and flash-linear-attention,
which only Qwen3.8 uses: without it the linear-attention layers run on a slow
reference implementation.
transformers 5.18.0 is the release the analyzer was tested with (on small
random-weight models); Qwen3-VL alone also runs on transformers 4.57. The first
run downloads the weights to the Hugging Face cache: about 17.5 GB for
Qwen/Qwen3-VL-8B-Instruct, about 55.6 GB for Qwen/Qwen3.8-27B.

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceará - UFC - Fortaleza, Ceará, Brazil
License: Academic Research
"""

from __future__ import annotations

import argparse
import ast
import csv
import gc
import glob
import hashlib
import json
import os
import platform
import random
import re
import statistics
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sauron_eye as analyzer_module  # noqa: E402
from sauron_eye import (  # noqa: E402
    DEFAULT_MODEL, DEFAULT_SYSTEM_PROMPT, SauronEye, SauronEyeFaceNotDetected,
    SauronEyeResponseError)


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

# Longest side, in pixels, of the annotated copies.
ANNOTATED_SIDE = 768

# Raw answers longer than this are shortened in summary.md (they stay whole in
# records.jsonl).
EXCERPT = 400

# Colors of the drawings.
VLM_COLOR = (230, 30, 30)          # face box of the VLM
DEEPFACE_COLOR = (30, 90, 230)     # face box of DeepFace (RetinaFace)
LEFT_COLOR = (255, 200, 0)         # landmarks on the person's left
RIGHT_COLOR = (0, 220, 120)        # landmarks on the person's right
NOSE_COLOR = (255, 255, 255)


# =============================================================================
# IMAGES
# =============================================================================

def collect_images(inputs: List[str]) -> List[str]:
    """Image files named by `inputs`: files, folders (recursive) or wildcards."""
    found = []
    for item in inputs:
        for match in sorted(glob.glob(item)) or [item]:
            if os.path.isdir(match):
                for root, dirs, files in os.walk(match):
                    dirs.sort()
                    found.extend(os.path.join(root, name) for name in sorted(files)
                                 if name.lower().endswith(IMAGE_EXTENSIONS))
            elif os.path.isfile(match) and match.lower().endswith(IMAGE_EXTENSIONS):
                found.append(match)
    unique, seen = [], set()
    for path in found:
        key = os.path.abspath(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def sample_images(paths: List[str], n: int, seed: int) -> List[str]:
    """`n` images spread over the folders: one per folder in turn, in a seeded order."""
    if n <= 0 or n >= len(paths):
        return list(paths)
    rng = random.Random(seed)
    groups: Dict[str, List[str]] = {}
    for path in paths:
        groups.setdefault(os.path.dirname(os.path.abspath(path)), []).append(path)
    for folder in sorted(groups):
        rng.shuffle(groups[folder])
    chosen = []
    while len(chosen) < n:
        for folder in sorted(groups):
            if groups[folder] and len(chosen) < n:
                chosen.append(groups[folder].pop())
    return chosen


# =============================================================================
# DEEPFACE TABLES (optional comparison)
# =============================================================================

class DeepFaceTables:
    """
    Rows of the tables written by analyze_faces.py, looked up per image.

    For <folder>/<prompt>/<i>.png the table is <folder>/DataFrame_<prompt>.csv
    and the row is the one whose `id_image` is <i>. Only the region, the age and
    the dominant labels are read.
    """

    def __init__(self):
        self._tables: Dict[str, Optional[Dict[str, dict]]] = {}

    @staticmethod
    def table_path(image_path: str) -> str:
        folder = os.path.dirname(os.path.abspath(image_path))
        return os.path.join(os.path.dirname(folder), "DataFrame_" + os.path.basename(folder) + ".csv")

    def _load(self, csv_path: str) -> Optional[Dict[str, dict]]:
        if csv_path not in self._tables:
            rows = None
            if os.path.isfile(csv_path):
                rows = {}
                with open(csv_path, newline="", encoding="utf-8-sig") as f:
                    for row in csv.DictReader(f):
                        rows[str(row.get("id_image", "")).strip()] = row
            self._tables[csv_path] = rows
        return self._tables[csv_path]

    def lookup(self, image_path: str) -> Tuple[str, Optional[dict]]:
        """("no table" | "no row" | "ok", row with the fields that are compared)."""
        rows = self._load(self.table_path(image_path))
        if rows is None:
            return "no table", None
        stem = os.path.splitext(os.path.basename(image_path))[0]
        row = rows.get(stem)
        if row is None and stem.isdigit():
            row = rows.get(str(int(stem)))
        if row is None:
            return "no row", None
        region = None
        try:   # the cell is the repr of a dict; numpy scalars print as np.int64(7)
            text = re.sub(r"np\.\w+\(([^()]*)\)", r"\1", row.get("region") or "")
            region = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            pass
        try:   # a cell missing from a short row is None
            age = int(float(row.get("age") or ""))
        except (ValueError, OverflowError):
            age = None
        return "ok", {"age": age, "region": region if isinstance(region, dict) else None,
                      "dominant_gender": row.get("dominant_gender"),
                      "dominant_emotion": row.get("dominant_emotion"),
                      "dominant_race": row.get("dominant_race"),
                      "shape_dominant": row.get("shape_dominant")}


def box_iou(a: dict, b: dict) -> Optional[float]:
    """Intersection over union of two regions with x, y, w, h."""
    try:
        ax, ay, aw, ah = (float(a[k]) for k in ("x", "y", "w", "h"))
        bx, by, bw, bh = (float(b[k]) for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        return None
    inter_w = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    inter_h = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - inter_w * inter_h
    return inter_w * inter_h / union if union > 0 else None


# =============================================================================
# CHECKS ON ONE RECORD
# =============================================================================

def region_checks(region: dict) -> Dict[str, Any]:
    """Plausibility of one region: landmarks given, inside the box, sides respected."""
    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
    points = {name: region.get(name) for name in
              ("left_eye", "right_eye", "nose", "mouth_left", "mouth_right")}
    given = {name: point for name, point in points.items() if point}
    inside = sum(1 for px, py in given.values() if x <= px <= x + w and y <= py <= y + h)
    checks = {"landmarks_given": len(given), "landmarks_inside": inside, "sides_ok": None}
    # Left and right are the person's own: on a frontal face the left eye and
    # the left mouth corner fall on the right-hand side of the image.
    pairs = [(given.get("left_eye"), given.get("right_eye")),
             (given.get("mouth_left"), given.get("mouth_right"))]
    pairs = [(left, right) for left, right in pairs if left and right]
    if pairs:
        checks["sides_ok"] = all(left[0] > right[0] for left, right in pairs)
    return checks


def annotate(image_path: str, out_path: str, faces: List[dict], deepface_region: Optional[dict]):
    """Save a reduced copy of the image with the boxes and landmarks drawn."""
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    scale = min(1.0, ANNOTATED_SIDE / max(image.size))
    if scale < 1.0:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    draw = ImageDraw.Draw(image)
    line = max(2, round(max(image.size) / 300))
    radius = max(3, round(max(image.size) / 180))

    def rectangle(region, color):
        x, y, w, h = (region[k] * scale for k in ("x", "y", "w", "h"))
        draw.rectangle([x, y, x + w, y + h], outline=color, width=line)

    if deepface_region:
        rectangle(deepface_region, DEEPFACE_COLOR)
    for face in faces:
        rectangle(face["region"], VLM_COLOR)
        for name, color in (("left_eye", LEFT_COLOR), ("mouth_left", LEFT_COLOR),
                            ("right_eye", RIGHT_COLOR), ("mouth_right", RIGHT_COLOR),
                            ("nose", NOSE_COLOR)):
            point = face["region"].get(name)
            if point:
                px, py = point[0] * scale, point[1] * scale
                draw.ellipse([px - radius, py - radius, px + radius, py + radius],
                             fill=color, outline=(0, 0, 0))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    image.save(out_path, format="JPEG", quality=85)


def keep_out_of_git(folder: str):
    """Write a .gitignore that hides everything in `folder` (copies of corpus images)."""
    os.makedirs(folder, exist_ok=True)
    ignore = os.path.join(folder, ".gitignore")
    if not os.path.exists(ignore):
        with open(ignore, "w", encoding="utf-8") as f:
            f.write("# Copies of corpus images: not committed unless this file is removed.\n*\n")


# =============================================================================
# ENVIRONMENT
# =============================================================================

def file_md5(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return None


def package_version(name: str) -> Optional[str]:
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "installed"))
    except Exception:       # a broken install must not stop the report
        return None


def gpu_state() -> List[dict]:
    """Name and memory of every CUDA device (empty without torch or without CUDA)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return []
        state = []
        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            state.append({"index": index, "name": torch.cuda.get_device_name(index),
                          "total_gb": round(total / 1e9, 1), "free_gb": round(free / 1e9, 1),
                          "allocated_by_this_process_gb": round(torch.cuda.memory_allocated(index) / 1e9, 1)})
        return state
    except Exception:
        return []


def command_line() -> str:
    """The command as typed, with the value of --api-key hidden."""
    words, hide = [], False
    for word in sys.argv:
        if hide:
            words.append("***")
            hide = False
        elif word == "--api-key":
            words.append(word)
            hide = True
        elif word.startswith("--api-key="):
            words.append("--api-key=***")
        else:
            words.append(word)
    return " ".join(words)


def weights_size_gb(model_id: str) -> Optional[float]:
    """Size of the weight files of a model: a local folder, or a repository on the Hub."""
    try:
        if os.path.isdir(model_id):
            files = {name: os.path.getsize(os.path.join(model_id, name)) for name in os.listdir(model_id)}
        else:
            from huggingface_hub import HfApi
            info = HfApi().model_info(model_id, files_metadata=True)
            files = {sibling.rfilename: sibling.size or 0 for sibling in info.siblings}
    except Exception:       # offline, private repository, unknown id: size unknown
        return None
    for extension in (".safetensors", ".bin"):      # a repository may carry both formats
        sizes = [size for name, size in files.items() if name.endswith(extension)]
        if sizes:
            return round(sum(sizes) / 1e9, 2)
    return None


def memory_shortfall(weights_gb: Optional[float], load_in_4bit: bool, gpus: List[dict]) -> Optional[str]:
    """
    Message when the free GPU memory is clearly too small for the model, else None.

    Loading anyway would either push part of the model to the CPU or take the
    memory another job on the same GPU still needs, so the model is skipped.
    """
    if not gpus or weights_gb is None:
        return None
    needed = weights_gb * (0.35 if load_in_4bit else 1.0) * 1.15 + 3.0
    free = sum(gpu["free_gb"] for gpu in gpus)
    if free >= needed:
        return None
    return (f"about {needed:.0f} GB of GPU memory needed ({weights_gb:.1f} GB of weights), "
            f"{free:.1f} GB free. Not loaded; free the GPU, or pass --force to load anyway.")


def environment_report(args: argparse.Namespace, prompt_path: str) -> dict:
    settings = {key: value for key, value in vars(args).items() if key not in ("images", "api_key")}
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "command": command_line(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {name: package_version(name) for name in
                     ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes",
                      "openai", "PIL", "fla", "causal_conv1d")},
        "gpus_before_loading": gpu_state(),
        "analyzer_file": analyzer_module.__file__,
        "analyzer_md5": file_md5(analyzer_module.__file__),
        "system_prompt": prompt_path,
        "system_prompt_md5": file_md5(prompt_path),
        "settings": settings,
    }


# =============================================================================
# ONE CONFIGURATION (model + coordinate frame)
# =============================================================================

def run_image(analyzer: SauronEye, path: str) -> dict:
    """Analyze one image and describe what happened, without raising."""
    analyzer.last_raw_response, analyzer.last_truncated = "", False
    entry = {"image": path, "status": "ok", "message": "", "faces": []}
    start = time.perf_counter()
    try:
        entry["faces"] = analyzer.analyze(path)
    except SauronEyeFaceNotDetected:
        entry["status"] = "no_face"
    except SauronEyeResponseError as error:
        entry["status"], entry["message"] = "response_error", str(error)
    except Exception as error:      # out of memory, unreadable file, server down...
        entry["status"] = "exception"
        entry["message"] = f"{type(error).__name__}: {error}"
    entry["seconds"] = round(time.perf_counter() - start, 2)
    entry["raw_answer"] = analyzer.last_raw_response
    entry["truncated"] = bool(analyzer.last_truncated)
    entry["answer_tokens"] = None
    tokenizer = getattr(getattr(analyzer, "processor", None), "tokenizer", None)
    if tokenizer is not None and entry["raw_answer"]:
        entry["answer_tokens"] = len(tokenizer(entry["raw_answer"], add_special_tokens=False)["input_ids"])
    try:
        with Image.open(path) as image:
            entry["width"], entry["height"] = ImageOps.exif_transpose(image).size
    except Exception:
        entry["width"] = entry["height"] = None
    return entry


def median(values: List[float]) -> Optional[float]:
    return round(statistics.median(values), 2) if values else None


def one_line(text: Any) -> str:
    """`text` on a single line: error messages of the libraries span several."""
    return " ".join(str(text).split())


def summarize(entries: List[dict], repeats: List[Tuple[dict, dict]], compare: bool) -> dict:
    """Numbers of one configuration, from its per-image entries."""
    status = Counter(entry["status"] for entry in entries)
    messages = Counter(one_line(entry["message"]).split(". ")[0][:120] for entry in entries
                       if entry["status"] in ("response_error", "exception"))
    ok = [entry for entry in entries if entry["status"] == "ok"]
    answered = [entry for entry in entries if entry["status"] != "exception"]
    faces = [face for entry in ok for face in entry["faces"]]
    checks = [region_checks(face["region"]) for face in faces]
    given = sum(check["landmarks_given"] for check in checks)
    sides = [check["sides_ok"] for check in checks if check["sides_ok"] is not None]
    sizes = Counter(f"{entry['width']}x{entry['height']}" for entry in entries if entry["width"])
    summary = {
        "images": len(entries),
        "image_sizes": dict(sizes.most_common()),
        "valid_records": status["ok"], "no_face": status["no_face"],
        "response_errors": status["response_error"], "exceptions": status["exception"],
        "cut_by_token_budget": sum(1 for entry in entries if entry["truncated"]),
        "error_messages": dict(messages.most_common()),
        "faces_per_valid_image": Counter(len(entry["faces"]) for entry in ok),
        "seconds_median": median([entry["seconds"] for entry in answered]),
        "seconds_max": max((entry["seconds"] for entry in answered), default=None),
        "answer_tokens_median": median([entry["answer_tokens"] for entry in answered
                                        if entry["answer_tokens"]]),
        "landmarks_given": given, "landmarks_possible": 5 * len(faces),
        "landmarks_inside_box": sum(check["landmarks_inside"] for check in checks),
        "sides_respected": sum(1 for value in sides if value), "sides_checked": len(sides),
        "repeated": len(repeats),
        "repeated_identical": sum(1 for first, second in repeats
                                  if (first["status"], first["faces"]) == (second["status"], second["faces"])),
    }
    summary["faces_per_valid_image"] = {str(k): v for k, v in sorted(summary["faces_per_valid_image"].items())}
    if compare:
        lookup = Counter(entry.get("deepface_lookup", "no table") for entry in entries)
        both = [(entry["faces"][0], entry["deepface"]) for entry in ok if entry.get("deepface")]
        ious = [value for value in (box_iou(face["region"], row["region"]) for face, row in both
                                    if row["region"]) if value is not None]
        ages = [abs(face["age"] - row["age"]) for face, row in both if row["age"] is not None]
        agreement = {}
        for key in ("dominant_gender", "dominant_race", "dominant_emotion", "shape_dominant"):
            pairs = [(face.get(key), row.get(key)) for face, row in both if face.get(key) and row.get(key)]
            agreement[key] = {"same": sum(1 for a, b in pairs if a == b), "compared": len(pairs)}
        summary["deepface"] = {
            "rows_found": lookup["ok"], "images_without_row": lookup["no row"],
            "images_without_table": lookup["no table"],
            "both_have_a_face": len(both),
            "vlm_valid_where_deepface_has_no_row": sum(1 for entry in ok if entry.get("deepface_lookup") == "no row"),
            "agreement": agreement,
            "age_abs_difference_median": median(ages),
            "region_iou_median": median(ious),
            "region_iou_at_least_half": sum(1 for value in ious if value >= 0.5),
            "regions_compared": len(ious),
        }
    return summary


def run_model(model_id: str, coord_spaces: List[str], images: List[str], args: argparse.Namespace,
              out_dir: str, records_file, tables: Optional[DeepFaceTables]) -> Dict[str, dict]:
    """Load one model and run it in each coordinate frame. Returns {label: result}."""
    results: Dict[str, dict] = {}
    weights_gb = weights_size_gb(model_id) if args.backend == "transformers" else None
    print(f"\n=== {model_id}: loading" + (f" ({weights_gb} GB of weights)" if weights_gb else ""), flush=True)
    if args.backend == "transformers" and not args.force:
        shortfall = memory_shortfall(weights_gb, args.load_in_4bit, gpu_state())
        if shortfall:
            print(f"    skipped: {shortfall}", flush=True)
            for space in coord_spaces:
                results[f"{model_id} [{space}]"] = {"loaded": False, "load_error": shortfall,
                                                    "weights_gb": weights_gb, "traceback": [shortfall]}
            return results
    start = time.perf_counter()
    try:
        analyzer = SauronEye(
            model_id=model_id, system_prompt_path=args.system_prompt, backend=args.backend,
            machine_url=args.machine_url, api_key=args.api_key,
            enable_thinking=True if args.enable_thinking else False,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            coord_space=coord_spaces[0], load_in_4bit=args.load_in_4bit)
    except Exception as error:
        detail = {"loaded": False, "load_error": f"{type(error).__name__}: {error}",
                  "traceback": traceback.format_exc().strip().splitlines()[-12:]}
        print(f"    could not load: {one_line(detail['load_error'])}", flush=True)
        for space in coord_spaces:
            results[f"{model_id} [{space}]"] = dict(detail)
        return results
    load = {"loaded": True, "load_seconds": round(time.perf_counter() - start, 1),
            "weights_gb": weights_gb,
            "gpus_after_loading": gpu_state() if args.backend == "transformers" else [],
            "body_labels": analyzer.body_labels,
            "max_new_tokens": analyzer.max_new_tokens, "enable_thinking": analyzer.enable_thinking}
    if args.backend == "transformers":
        load["model_class"] = type(analyzer.model).__name__
        load["dtype"] = str(analyzer.model.dtype)
        placement = getattr(analyzer.model, "hf_device_map", None) or {"": analyzer.model.device}
        load["placed_on"] = sorted({str(device) for device in placement.values()})
        load["thinking_switch_in_template"] = "enable_thinking" in analyzer._template_text
    print(f"    loaded in {load['load_seconds']} s", flush=True)

    for space in coord_spaces:
        label = f"{model_id} [{space}]"
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{model_id}_{space}")
        analyzer.coord_space = space
        print(f"\n--- {label}", flush=True)
        entries = []
        for index, path in enumerate(images, 1):
            entry = run_image(analyzer, path)
            entry["configuration"] = label
            if tables is not None:
                entry["deepface_lookup"], entry["deepface"] = tables.lookup(path)
            entries.append(entry)
            records_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            records_file.flush()
            note = f" ({one_line(entry['message'])[:70]})" if entry["message"] else ""
            print(f"    [{index}/{len(images)}] {entry['status']:14s} {entry['seconds']:7.1f} s  "
                  f"{path}{note}", flush=True)
            if not args.no_annotate and entry["status"] == "ok":
                group = os.path.basename(os.path.dirname(os.path.abspath(path)))
                stem = os.path.splitext(os.path.basename(path))[0]
                target = os.path.join(out_dir, "annotated", slug, f"{group}__{stem}.jpg")
                try:
                    annotate(path, target, entry["faces"],
                             (entry.get("deepface") or {}).get("region"))
                except Exception as error:
                    print(f"        annotation skipped: {error}", flush=True)

        repeats = []
        for first in entries[:max(0, args.repeat)]:
            second = run_image(analyzer, first["image"])
            second["configuration"], second["repeat"] = label, True
            records_file.write(json.dumps(second, ensure_ascii=False) + "\n")
            records_file.flush()
            repeats.append((first, second))
        if repeats:
            same = sum(1 for a, b in repeats if (a["status"], a["faces"]) == (b["status"], b["faces"]))
            print(f"    second run identical: {same}/{len(repeats)}", flush=True)

        result = dict(load)
        result.update(summarize(entries, repeats, tables is not None))
        result["gpus_after_running"] = gpu_state() if args.backend == "transformers" else []
        result["failed_answers"] = [
            {"image": entry["image"], "status": entry["status"], "message": entry["message"],
             "raw_answer": entry["raw_answer"][:EXCERPT]}
            for entry in entries if entry["status"] in ("response_error", "exception")][:8]
        results[label] = result

    # Free the GPU before the next model.
    for name in ("model", "processor", "client"):
        if hasattr(analyzer, name):
            delattr(analyzer, name)
    del analyzer
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return results


# =============================================================================
# REPORT
# =============================================================================

def write_report(out_dir: str, environment: dict, results: Dict[str, dict], images: List[str],
                 compare: bool):
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"environment": environment, "images": images, "results": results},
                  f, indent=2, ensure_ascii=False)

    labels = list(results)

    def row(title, getter):
        cells = []
        for label in labels:
            try:
                value = getter(results[label])
            except (KeyError, TypeError, IndexError):
                value = None
            # One line and no bare "|": either would end the table row early.
            cells.append("-" if value is None else one_line(value).replace("|", "\\|"))
        return f"| {title} | " + " | ".join(cells) + " |"

    def ratio(numerator, denominator):
        return lambda r: f"{r[numerator]} / {r[denominator]}" if r[denominator] else None

    def gpu_used(r):
        gpus = r["gpus_after_loading"]
        return f"{sum(g['allocated_by_this_process_gb'] for g in gpus):.1f} GB" if gpus else None

    packages = environment["packages"]
    gpus = environment["gpus_before_loading"]
    lines = [
        "# VLM analyzer validation",
        "",
        f"- Date: {environment['date']}",
        f"- Images: {len(images)}, from {len({os.path.dirname(os.path.abspath(p)) for p in images})} folders",
        f"- Python {environment['python']}, torch {packages['torch']}, transformers {packages['transformers']}, "
        f"torchvision {packages['torchvision']}, accelerate {packages['accelerate']}",
        f"- Optional kernels: flash-linear-attention {'yes' if packages['fla'] else 'no'}, "
        f"causal-conv1d {'yes' if packages['causal_conv1d'] else 'no'}",
        "- GPUs before loading: " + ("; ".join(f"{g['name']}, {g['free_gb']} of {g['total_gb']} GB free"
                                               for g in gpus) if gpus else "none seen by torch"),
        f"- Analyzer md5 {environment['analyzer_md5']}, system prompt md5 {environment['system_prompt_md5']}",
        f"- Command: `{environment['command']}`",
        "",
        "| | " + " | ".join(labels) + " |",
        "|---|" + "---|" * len(labels),
        row("Loaded", lambda r: "yes" if r["loaded"] else "NO: " + one_line(r["load_error"])[:160]),
        row("Weight files", lambda r: f"{r['weights_gb']} GB" if r["weights_gb"] else None),
        row("Load time", lambda r: f"{r['load_seconds']} s"),
        row("GPU memory held after loading", gpu_used),
        row("Model class, dtype", lambda r: f"{r['model_class']}, {r['dtype']}"),
        row("Weights placed on", lambda r: ", ".join(r["placed_on"])),
        row("Image sizes", lambda r: ", ".join(f"{size}: {count}" for size, count in
                                                r["image_sizes"].items()) or None),
        row("Valid records", ratio("valid_records", "images")),
        row("No face (`[]`)", lambda r: r["no_face"]),
        row("Rejected answers", lambda r: r["response_errors"]),
        row("Other failures", lambda r: r["exceptions"]),
        row("Answers that hit the token budget", lambda r: r["cut_by_token_budget"]),
        row("Faces per valid image", lambda r: ", ".join(f"{k} face(s): {v}" for k, v in
                                                         r["faces_per_valid_image"].items()) or None),
        row("Seconds per image, median", lambda r: r["seconds_median"]),
        row("Seconds per image, maximum", lambda r: r["seconds_max"]),
        row("Answer length in tokens, median", lambda r: r["answer_tokens_median"]),
        row("Second run identical", ratio("repeated_identical", "repeated")),
        row("Landmarks given", ratio("landmarks_given", "landmarks_possible")),
        row("Landmarks inside the face box", ratio("landmarks_inside_box", "landmarks_given")),
        row("Person's left and right respected", ratio("sides_respected", "sides_checked")),
    ]
    if compare:
        lines += [
            row("DeepFace rows found for the images", lambda r: f"{r['deepface']['rows_found']} / {r['images']}"),
            row("Images where both report a face", lambda r: r["deepface"]["both_have_a_face"]),
            row("Valid VLM record where DeepFace has no row",
                lambda r: r["deepface"]["vlm_valid_where_deepface_has_no_row"]),
        ]
        for key, title in (("dominant_gender", "Same dominant gender"), ("dominant_race", "Same dominant race"),
                           ("dominant_emotion", "Same dominant emotion"), ("shape_dominant", "Same body shape")):
            lines.append(row(title, lambda r, key=key: (
                f"{r['deepface']['agreement'][key]['same']} / {r['deepface']['agreement'][key]['compared']}"
                if r["deepface"]["agreement"][key]["compared"] else None)))
        lines += [
            row("Age, median absolute difference", lambda r: r["deepface"]["age_abs_difference_median"]),
            row("Region IoU with RetinaFace, median", lambda r: r["deepface"]["region_iou_median"]),
            row("Regions with IoU of 0.5 or more", lambda r: (
                f"{r['deepface']['region_iou_at_least_half']} / {r['deepface']['regions_compared']}"
                if r["deepface"]["regions_compared"] else None)),
        ]
    lines += ["", "Rows comparing with DeepFace measure agreement between two instruments on the same "
                  "images. Neither is ground truth." if compare else
              "No comparison with DeepFace was requested (`--compare-deepface`).", ""]

    for label in labels:
        result = results[label]
        if not result.get("loaded"):
            lines += [f"## {label}: not loaded", "", "```", *result.get("traceback", []), "```", ""]
            continue
        if result["error_messages"]:
            lines += [f"## {label}: rejected answers and failures", ""]
            lines += [f"- {count} x {message}" for message, count in result["error_messages"].items()]
            lines.append("")
            for failed in result["failed_answers"]:
                excerpt = failed["raw_answer"].replace("```", "'''")
                lines += [f"`{failed['image']}`: {one_line(failed['message'])[:200]}", "", "```",
                          excerpt if excerpt else "(empty answer)", "```", ""]
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")


# =============================================================================
# COMMAND LINE
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run sauron_eye.py with the real weights on a sample of images "
                    "and report compliance, timing and region plausibility.")
    parser.add_argument("images", nargs="+", help="image files, folders (recursive) or wildcards")
    parser.add_argument("--model", nargs="+", default=[DEFAULT_MODEL],
                        help=f"one or more models, run one after the other (default: {DEFAULT_MODEL})")
    parser.add_argument("--coord-space", nargs="+", choices=["norm1000", "pixel"], default=["norm1000"],
                        help="coordinate frame(s) to try; give both to compare them")
    parser.add_argument("--n", type=int, default=24, help="images to analyze (0: all)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the image sample")
    parser.add_argument("--repeat", type=int, default=4,
                        help="images analyzed a second time, to check that the record is the same")
    parser.add_argument("--backend", choices=["transformers", "openai"], default="transformers")
    parser.add_argument("--machine-url", default=None)
    parser.add_argument("--api-key", default="lm-studio")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="load a model even when the free GPU memory looks too small for it")
    parser.add_argument("--compare-deepface", action="store_true",
                        help="compare with the DataFrame_<prompt>.csv written by analyze_faces.py")
    parser.add_argument("--no-annotate", action="store_true", help="do not save annotated copies")
    parser.add_argument("--out", default=None, help="output folder")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    found = collect_images(args.images)
    if not found:
        print("No image found in: " + ", ".join(args.images))
        return 2
    images = sample_images(found, args.n, args.seed)
    out_dir = args.out or os.path.join(HERE, "vlm_validation", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)

    prompt_path = args.system_prompt
    if not os.path.isfile(prompt_path) and not os.path.dirname(prompt_path):
        prompt_path = os.path.join(HERE, prompt_path)
    environment = environment_report(args, prompt_path)
    with open(os.path.join(out_dir, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(environment, f, indent=2, ensure_ascii=False)
    print(f"{len(images)} of {len(found)} images; output in {out_dir}", flush=True)

    if not args.no_annotate:
        keep_out_of_git(os.path.join(out_dir, "annotated"))
    tables = DeepFaceTables() if args.compare_deepface else None
    results: Dict[str, dict] = {}
    with open(os.path.join(out_dir, "records.jsonl"), "w", encoding="utf-8") as records_file:
        for model_id in args.model:
            results.update(run_model(model_id, args.coord_space, images, args, out_dir,
                                     records_file, tables))
            write_report(out_dir, environment, results, images, args.compare_deepface)

    print(f"\nReport: {os.path.join(out_dir, 'summary.md')}", flush=True)
    return 0 if all(result.get("loaded") for result in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
