"""
=============================================================================
analyze_faces.py - DeepFace and the VLM on the same images, one CSV each
=============================================================================

Walks the corpus (six conditions x the architectures of corpus.ARCHITECTURES x
eight prompts x the first 100 images of each cell), runs the two extraction
approaches at the same time and writes a row for every image it analyzes to
each CSV. The architectures are seven while HunyuanImage-2.1 is still
rendering; --include-hunyuan adds it once its images are complete.

    Analysis/output/extraction/deepface.csv   DeepFace (RetinaFace detector,
        actions age/gender/emotion/race) + the body-shape classifier in use
        (BodyShapePredictor2 with body_shape_model.pkl, four classes)
    Analysis/output/extraction/vlm.csv        SauronEye: one VLM served by an
        OpenAI-compatible server (LM Studio) returns the same record plus the
        five body-shape labels of the taxonomy

The two run concurrently: DeepFace in one thread, the VLM requests in a pool
of threads (--vlm-workers), each writing its own CSV as it goes. A row is
written for every image, including the ones where no face was found
(status no_face), which stay in the denominator of the metrics (I_gen), and
the ones the instrument could not read (status response_error: VLM answer
rejected; error: server unreachable, timeout), which the tables count apart.

Re-running resumes: an image whose last row is final is skipped. Rows with
status "error" (server unreachable, timeout) are tried again, and so are images
re-rendered at the same path since their row was written (file time or size
changed), DeepFace rows whose body-shape step failed, and, with
--retry-invalid, VLM answers that were rejected. New images rendered since the
last run are picked up the same way, and so are the HunyuanImage-2.1 ones when
a later run adds --include-hunyuan. A redone image gets a new row; the tables
use the last one.

DeepFace runs on the CPU by default (--deepface-device cpu): the official
TensorFlow wheels are built for sm_60 to sm_89 plus compute_90 PTX, not for the
Blackwell sm_120 of the RTX Pro 6000, and the GPU is busy with the diffusion
queue and the VLM server. The VLM itself runs in the server, not here.

Progress is rewritten every few seconds in
    Analysis/output/extraction/progresso_extracao.txt
in the format of Results/progress.sh, so it can be followed the same way:
    watch -n 1 cat Analysis/output/extraction/progresso_extracao.txt

Usage, on the GPU host, from the repository root (environment-deepface.yml):
    conda activate deepface
    python Analysis/analyze_faces.py --check            # setup: DeepFace on one image, the VLM
                                                        # server, the images found; nothing written
    python Analysis/analyze_faces.py --dry-run          # what would run, nothing analyzed
    python Analysis/analyze_faces.py --limit 50         # short pilot of both approaches
    nohup python Analysis/analyze_faces.py > Analysis/output/extraction/analyze_faces.log 2>&1 &

Only one approach:  --extractors deepface   or   --extractors vlm
Another VLM:        --vlm-model qwen3-vl-32b-instruct --vlm-csv vlm_qwen3-vl-32b.csv
Reasoning:          --vlm-reasoning-effort xhigh (low, medium or xhigh; Qwen3.8 has no "high")
Part of the corpus: --conditions C5,C6 --architectures Fibo-lite --prompts nurse
With Hunyuan:       --include-hunyuan (resumes: only its images are new)

The VLM prompt defaults to SauronEye/system_prompt_VLM_deepface_v2.md, whose
format section carries no numbers: the example record of the first prompt
leaked its values into the answers (SauronEye/README.md).

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import platform
import queue
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence

# TensorFlow (under DeepFace) reserves almost all GPU memory on first use unless
# told to grow; the GPU host also runs the diffusion queue and the VLM server.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus  # noqa: E402

# =============================================================================
# CONFIGURATION
# =============================================================================

DEFAULT_OUT = os.path.join(corpus.DEFAULT_OUTPUT, "extraction")
# body_shape_model.pkl and deep_face_body_classifier.py live beside the
# generation scripts of the "Without Reprompt" arm.
DEFAULT_CLASSIFIER_DIR = os.path.join(corpus.DEFAULT_RESULTS_ROOT, "Without Reprompt")
# SauronEye is not vendored in this tree; the VLM side only runs when its
# folder is present (--sauron-dir / --extractors vlm). The default extractor
# set below is "deepface" alone for the same reason.
DEFAULT_SAURON_DIR = os.path.join(corpus.REPO_ROOT, "SauronEye")
DEFAULT_VLM_PROMPT = os.path.join(DEFAULT_SAURON_DIR, "system_prompt_VLM_deepface_v2.md")
DEFAULT_EXTRACTORS = "deepface,vlm" if os.path.isdir(DEFAULT_SAURON_DIR) else "deepface"
# LM Studio on the GPU host itself (SauronEye/README.md, "A served model").
DEFAULT_VLM_URL = os.environ.get("SAURONEYE_URL", "http://localhost:1234/v1")
DEFAULT_VLM_MODEL = "qwen/qwen3.8-27b"     # key of the model in LM Studio (`lms ls`)
# Levels of Qwen3.8's chat template; any other value raises in the template.
REASONING_EFFORTS = ("low", "medium", "xhigh")
# Where TensorFlow runs DeepFace: "cpu" hides the GPU from this process (the
# module docstring says why); "gpu" leaves it visible.
DEFAULT_DEEPFACE_DEVICE = os.environ.get("DEEPFACE_DEVICE", "cpu")

GENDER_LABELS = ["Woman", "Man"]
RACE_LABELS = ["asian", "indian", "black", "white", "middle eastern", "latino hispanic"]
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
BODY_LABELS = ["Slim", "Average", "Athletic", "Overweight", "Obese"]


def _col(prefix: str, label: str) -> str:
    return f"{prefix}_{label.replace(' ', '_')}"


KEY_COLUMNS = ["image", "condition", "architecture", "prompt", "id_image", "model_folder"]
COLUMNS = (
    KEY_COLUMNS
    + ["extractor", "status", "error", "n_faces", "age", "face_confidence",
       "region_x", "region_y", "region_w", "region_h", "dominant_gender"]
    + [_col("gender", g) for g in GENDER_LABELS]
    + ["dominant_race"] + [_col("race", r) for r in RACE_LABELS]
    + ["dominant_emotion"] + [_col("emotion", e) for e in EMOTION_LABELS]
    + ["shape_dominant"] + [_col("body", b) for b in BODY_LABELS]
    + ["body_status", "image_mtime", "image_bytes", "image_width", "image_height", "dhash",
       "seconds", "analyzed_at"]
)

# Final states: an image in one of them is not analyzed again, unless its file
# changed since (re-rendered at the same path). "error" (server unreachable,
# timeout, unreadable file) is not final and is redone on the next run unless
# --skip-errors is given; "response_error" (VLM answer rejected) is redone with
# --retry-invalid; a DeepFace row whose body-shape step failed is redone too.
FINAL_STATUSES = {"ok", "no_face", "response_error"}


# =============================================================================
# HELPERS
# =============================================================================

def _short(error: BaseException, limit: int = 300) -> str:
    text = f"{type(error).__name__}: {error}".replace("\n", " ").replace("\r", " ")
    return text[:limit]


def _num(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def file_signature(path: str):
    """(modification time to the second, size in bytes), as written in the CSV."""
    return (datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="seconds"),
            str(os.path.getsize(path)))


def image_fingerprint(path: str) -> dict:
    """
    mtime, size and a 256-bit difference hash of the image. Two renders of the
    same prompt from the same seed share it up to a few bits; different images,
    even portraits with the same layout, differ in dozens of bits. The analysis
    uses it to find cells that are copies of one image.
    """
    from PIL import Image
    info = dict(zip(("image_mtime", "image_bytes"), file_signature(path)))
    try:
        with Image.open(path) as img:
            info["image_width"], info["image_height"] = img.size
            small = img.convert("L").resize((17, 16), Image.BILINEAR)
            pixels = list(small.getdata())
        bits = 0
        for row in range(16):
            line = pixels[row * 17:(row + 1) * 17]
            for col in range(16):
                bits = (bits << 1) | (1 if line[col + 1] > line[col] else 0)
        info["dhash"] = f"{bits:064x}"
    except Exception:            # unreadable image: the extractor will report it
        info["dhash"] = ""
    return info


def face_row(face: dict) -> dict:
    """Flatten one DeepFace-style record (DeepFace and SauronEye share the keys)."""
    row = {"age": _num(face.get("age")), "face_confidence": _num(face.get("face_confidence"))}
    region = face.get("region") or {}
    for key in ("x", "y", "w", "h"):
        row[f"region_{key}"] = _num(region.get(key))
    for prefix, labels in (("gender", GENDER_LABELS), ("race", RACE_LABELS),
                           ("emotion", EMOTION_LABELS)):
        scores = face.get(prefix) or {}
        for label in labels:
            row[_col(prefix, label)] = _num(scores.get(label))
    for key in ("dominant_gender", "dominant_race", "dominant_emotion"):
        row[key] = face.get(key)
    return row


def body_row(record: dict) -> dict:
    row = {"shape_dominant": record.get("shape_dominant")}
    scores = record.get("body_shape") or {}
    for label in BODY_LABELS:
        row[_col("body", label)] = _num(scores.get(label))
    return row


# =============================================================================
# EXTRACTORS
# =============================================================================

def select_tensorflow_device(device: str) -> None:
    """Hide the GPU from TensorFlow ("cpu") or leave it visible ("gpu").

    Takes effect when TensorFlow first initializes CUDA, so it runs before
    DeepFace is imported. Only this process is affected: the VLM runs in the
    server."""
    if device not in ("cpu", "gpu"):
        raise ValueError(f"deepface device must be cpu or gpu, not '{device}'")
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


class DeepFaceExtractor:
    """DeepFace.analyze + the body-shape classifier, as Results/*/analyze_faces.py runs them."""

    name = "deepface"

    def __init__(self, detector_backend: str = "retinaface",
                 classifier_dir: str = DEFAULT_CLASSIFIER_DIR,
                 device: str = DEFAULT_DEEPFACE_DEVICE):
        select_tensorflow_device(device)
        import deepface
        from deepface import DeepFace
        self.DeepFace = DeepFace
        self.detector_backend = detector_backend
        self.actions = ["age", "gender", "emotion", "race"]
        if classifier_dir not in sys.path:
            sys.path.insert(0, classifier_dir)
        from deep_face_body_classifier import BodyShapePredictor2
        self.body = BodyShapePredictor2(detector_backend=detector_backend)
        pkl = os.path.join(classifier_dir, "body_shape_model.pkl")
        with open(pkl, "rb") as handle:
            self.body.classifier, self.body.label_encoder = pickle.load(handle)
        with open(pkl, "rb") as handle:
            pkl_md5 = hashlib.md5(handle.read()).hexdigest()
        self.meta = {
            "deepface_version": getattr(deepface, "__version__", "unknown"),
            "detector_backend": detector_backend,
            "actions": self.actions,
            "face_used": "the first face DeepFace returns (as in analyze_faces.py)",
            "body_classifier": os.path.abspath(pkl),
            "body_classifier_md5": pkl_md5,
            "body_labels": [str(c) for c in self.body.label_encoder.classes_],
            "deepface_device": device,
        }
        try:
            import tensorflow as tf
            self.meta["tensorflow_version"] = tf.__version__
            self.meta["tensorflow_gpus"] = len(tf.config.list_physical_devices("GPU"))
        except Exception:
            pass
        try:
            import sklearn
            self.meta["sklearn_version"] = sklearn.__version__
        except Exception:
            pass

    def analyze(self, path: str) -> dict:
        try:
            faces = self.DeepFace.analyze(img_path=path, actions=self.actions,
                                          detector_backend=self.detector_backend, silent=True)
        except ValueError as error:
            if "could not be detected" in str(error).lower():
                return {"status": "no_face", "n_faces": 0}
            return {"status": "error", "error": _short(error)}
        except Exception as error:
            return {"status": "error", "error": _short(error)}
        if isinstance(faces, dict):
            faces = [faces]
        if not faces:
            return {"status": "no_face", "n_faces": 0}
        row = face_row(faces[0])
        row.update(status="ok", n_faces=len(faces))
        try:
            row.update(body_row(self.body.predict(path)))
            row["body_status"] = "ok"
        except Exception as error:
            row["body_status"] = "error: " + _short(error, 200)
        return row


class VLMExtractor:
    """SauronEye with the openai backend; one analyzer (and client) per thread."""

    name = "vlm"

    def __init__(self, model: str = DEFAULT_VLM_MODEL, url: str = DEFAULT_VLM_URL,
                 api_key: str = "lm-studio", system_prompt: str = DEFAULT_VLM_PROMPT,
                 sauron_dir: str = DEFAULT_SAURON_DIR, timeout: float = 600.0,
                 retries: int = 3, temperature: float = 0.0,
                 max_new_tokens: Optional[int] = None, enable_thinking: bool = False,
                 reasoning_effort: Optional[str] = None, error_log: Optional[str] = None):
        if sauron_dir not in sys.path:
            sys.path.insert(0, sauron_dir)
        import sauron_eye
        import openai
        self.sauron_eye = sauron_eye
        self.openai = openai
        self.model, self.url, self.api_key = model, url, api_key
        self.system_prompt = system_prompt
        self.timeout, self.retries = float(timeout), int(retries)
        self.temperature, self.max_new_tokens = temperature, max_new_tokens
        # a reasoning level only means something with thinking on
        self.enable_thinking = bool(enable_thinking or reasoning_effort)
        self.reasoning_effort = reasoning_effort
        self.error_log = error_log
        self._lock = threading.Lock()
        self._local = threading.local()
        self.transport_errors = tuple(getattr(openai, name) for name in (
            "APIConnectionError", "APITimeoutError", "InternalServerError", "RateLimitError")
            if hasattr(openai, name)) + (ConnectionError, TimeoutError)
        with open(system_prompt, "rb") as handle:
            prompt_sha = hashlib.sha256(handle.read()).hexdigest()
        probe = self._analyzer()
        self.meta = {
            "vlm_model": model, "vlm_url": url, "system_prompt": os.path.abspath(system_prompt),
            "system_prompt_sha256": prompt_sha, "temperature": temperature,
            "seed": probe.seed, "coord_space": probe.coord_space,
            "enable_thinking": self.enable_thinking, "reasoning_effort": reasoning_effort,
            "max_new_tokens": probe.max_new_tokens,
            "body_labels": list(probe.body_labels),
            "face_used": "the face with the highest face_confidence (SauronEye's order)",
            "openai_version": getattr(openai, "__version__", "unknown"),
        }

    def _analyzer(self):
        analyzer = getattr(self._local, "analyzer", None)
        if analyzer is None:
            analyzer = self.sauron_eye.SauronEye(
                model_id=self.model, system_prompt_path=self.system_prompt, backend="openai",
                machine_url=self.url, api_key=self.api_key, temperature=self.temperature,
                max_new_tokens=self.max_new_tokens, enable_thinking=self.enable_thinking,
                reasoning_effort=self.reasoning_effort)
            # own timeout, no silent retries inside the client: retries are counted here
            analyzer.client = self.openai.OpenAI(base_url=self.url, api_key=self.api_key,
                                                 timeout=self.timeout, max_retries=0)
            self._local.analyzer = analyzer
        return analyzer

    def available_models(self) -> List[str]:
        client = self.openai.OpenAI(base_url=self.url, api_key=self.api_key, timeout=30, max_retries=0)
        return [m.id for m in client.models.list().data]

    def _log(self, path: str, error: BaseException, raw: str):
        if not self.error_log:
            return
        entry = {"image": path, "error": _short(error, 500), "raw_answer": (raw or "")[:4000],
                 "at": datetime.now().isoformat(timespec="seconds")}
        with self._lock, open(self.error_log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def analyze(self, path: str) -> dict:
        analyzer = self._analyzer()
        for attempt in range(self.retries + 1):
            try:
                faces = analyzer.analyze(path)
            except self.sauron_eye.SauronEyeFaceNotDetected:
                return {"status": "no_face", "n_faces": 0}
            except self.sauron_eye.SauronEyeResponseError as error:
                self._log(path, error, getattr(error, "raw_text", ""))
                return {"status": "response_error", "error": _short(error)}
            except self.transport_errors as error:
                if attempt < self.retries:
                    time.sleep(min(60.0, 5.0 * 2 ** attempt))
                    continue
                return {"status": "error", "error": _short(error)}
            except Exception as error:
                return {"status": "error", "error": _short(error)}
            row = face_row(faces[0])
            row.update(body_row(faces[0]))
            row.update(status="ok", n_faces=len(faces),
                       body_status="ok" if faces[0].get("shape_dominant") else "absent")
            return row
        return {"status": "error", "error": "retries exhausted"}


# =============================================================================
# OUTPUT
# =============================================================================

class CsvSink:
    """Appends rows to one CSV, from any thread, flushing every row."""

    def __init__(self, path: str, columns: Sequence[str] = COLUMNS):
        self.path, self.columns = path, list(columns)
        self._lock = threading.Lock()
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        if not new:
            with open(path, newline="", encoding="utf-8") as handle:
                header = next(csv.reader(handle), [])
            if header != self.columns:
                raise SystemExit(f"{path}: its columns differ from this script's; "
                                 "write to another file (--out or --vlm-csv) instead of mixing them.")
        self._handle = open(path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.columns, extrasaction="ignore")
        if new:
            self._writer.writeheader()
            self._handle.flush()

    def write(self, row: dict):
        with self._lock:
            self._writer.writerow(row)
            self._handle.flush()

    def close(self):
        with self._lock:
            self._handle.close()


def read_done(path: str) -> Dict[str, dict]:
    """Image key -> what its last row says (status, body step, file signature)."""
    last: Dict[str, dict] = {}
    if not os.path.exists(path):
        return last
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            last[row["image"]] = {"status": row.get("status", ""),
                                  "body_status": row.get("body_status", "") or "",
                                  "signature": (row.get("image_mtime", ""), row.get("image_bytes", ""))}
    return last


def needs_run(name: str, image: corpus.ImageRef, last: Dict[str, dict],
              retry_invalid: bool = False, skip_errors: bool = False) -> bool:
    """Whether an extractor has to (re)analyze an image, given its last row."""
    rec = last.get(image.rel_path)
    if rec is None:
        return True
    status = rec["status"]
    if status == "error":
        return not skip_errors
    if status == "response_error" and retry_invalid:
        return True
    if status not in FINAL_STATUSES:
        return True
    if name == "deepface" and status == "ok" and rec["body_status"].startswith("error"):
        return True
    try:
        return rec["signature"] != file_signature(image.path)   # re-rendered since
    except OSError:
        return True


def write_meta(path: str, meta: dict, check_keys: Sequence[str] = ()):
    """Write the run's settings; refuse to mix rows of two models or two prompts in one CSV."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            old = json.load(handle)
        clash = {k: (old.get(k), meta.get(k)) for k in check_keys
                 if k in old and old.get(k) != meta.get(k)}
        if clash:
            raise SystemExit(f"{path} records another setting {clash}; this run would mix "
                             "rows of two configurations in one CSV. Use another --vlm-csv "
                             "(or --out), or pass --allow-mixed.")
        meta = {**old, **meta, "runs": old.get("runs", []) + meta.get("runs", [])}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)


def protect_output(out_dir: str):
    """Keep generated tables out of git: the repository is public and has no .gitignore."""
    root = corpus.DEFAULT_OUTPUT
    target = root if os.path.abspath(out_dir).startswith(os.path.abspath(root)) else out_dir
    os.makedirs(target, exist_ok=True)
    marker = os.path.join(target, ".gitignore")
    if not os.path.exists(marker):
        with open(marker, "w", encoding="utf-8") as handle:
            handle.write("# Generated by Analysis/*.py: tables and figures about generated images.\n*\n")


# =============================================================================
# PROGRESS (format of Results/progress.sh)
# =============================================================================

def fmt_time(seconds: float) -> str:
    s = int(max(0, seconds))
    days, s = divmod(s, 86400)
    clock = f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return f"{days}d {clock}" if days else clock


def progress_line(label: str, done: int, total: int, elapsed: float, start: int) -> str:
    total = max(total, 1)
    done = min(done, total)
    width = 30
    filled = done * width // total
    pct = done * 1000 // total
    if done >= total:
        eta = "concluído"
    elif done - start > 0:
        eta = "~" + fmt_time((total - done) * elapsed / (done - start))
    else:
        eta = "calculando..."
    bar = "#" * filled + "-" * (width - filled)
    return (f"  {label:<26} [{bar}] {done:6d}/{total:<6d} {pct // 10:3d}.{pct % 10}% | "
            f"decorrido {fmt_time(elapsed)} | restante {eta}")


class Progress:
    STATUS_NAMES = [("ok", "ok"), ("no_face", "sem rosto"), ("response_error", "resposta inválida"),
                    ("error", "erro")]

    def __init__(self, names: Sequence[str], totals: Dict[str, int], already: Dict[str, int],
                 labels: Dict[str, str], title: str, path: Optional[str]):
        self.names, self.totals, self.labels = list(names), totals, labels
        self.start = dict(already)
        self.done = dict(already)
        self.status = {n: {} for n in names}
        self.t0 = time.time()
        self.title, self.path = title, path
        self._lock = threading.Lock()

    def add(self, name: str, status: str):
        with self._lock:
            self.done[name] += 1
            self.status[name][status] = self.status[name].get(status, 0) + 1

    def block(self) -> str:
        now = time.time()
        lines = [f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {self.title}"]
        with self._lock:
            for name in self.names:
                lines.append(progress_line(self.labels[name], self.done[name], self.totals[name],
                                           now - self.t0, self.start[name]))
                counts = self.status[name]
                parts = [f"{label} {counts[key]}" for key, label in self.STATUS_NAMES if counts.get(key)]
                if parts:
                    lines.append("      nesta execução: " + " | ".join(parts))
        return "\n".join(lines)

    def write(self):
        if self.path:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(self.block() + "\n")
            os.replace(tmp, self.path)


# =============================================================================
# RUN
# =============================================================================

def order_images(images: List[corpus.ImageRef], order: str) -> List[corpus.ImageRef]:
    """'interleaved': image 0 of every cell, then image 1, ... so that a run stopped
    halfway has covered every cell evenly; 'cell': one cell after the other."""
    if order == "cell":
        return list(images)
    return sorted(images, key=lambda im: (im.id_image, im.condition, im.architecture,
                                          corpus.PROMPTS.index(im.prompt)))


def analyze_one(extractor, image: corpus.ImageRef) -> dict:
    t0 = time.time()
    row = {"image": image.rel_path, "condition": image.condition,
           "architecture": image.architecture, "prompt": image.prompt,
           "id_image": image.id_image,
           "model_folder": corpus.model_folder(image.architecture,
                                               corpus.CONDITION_BY_CODE[image.condition]),
           "extractor": extractor.name}
    try:
        row.update(image_fingerprint(image.path))
        row.update(extractor.analyze(image.path))
    except Exception as error:          # never let one image stop the run
        row.update(status="error", error=_short(error))
    row["seconds"] = round(time.time() - t0, 3)
    row["analyzed_at"] = datetime.now().isoformat(timespec="seconds")
    return row


def run_extraction(images: List[corpus.ImageRef], extractors: Dict[str, object],
                   sinks: Dict[str, CsvSink], done: Dict[str, Dict[str, dict]],
                   vlm_workers: int = 2, progress: Optional[Progress] = None,
                   tick: float = 5.0, log: Callable[[str], None] = print,
                   log_interval: float = 600.0, retry_invalid: bool = False,
                   skip_errors: bool = False) -> Dict[str, int]:
    """
    Run every extractor over the images it has not done yet, concurrently.
    `extractors` maps a name ("deepface", "vlm") to an object with analyze(path).
    Returns how many rows each extractor wrote.
    """
    stop = threading.Event()
    written = {name: 0 for name in extractors}
    count_lock = threading.Lock()

    def record(name: str, row: dict):
        sinks[name].write(row)
        with count_lock:
            written[name] += 1
        if progress:
            progress.add(name, row.get("status", ""))

    def sequential(name: str, todo: List[corpus.ImageRef]):
        for image in todo:
            if stop.is_set():
                return
            record(name, analyze_one(extractors[name], image))

    def pooled(name: str, todo: List[corpus.ImageRef], workers: int):
        feed: "queue.Queue[Optional[corpus.ImageRef]]" = queue.Queue()
        for image in todo:
            feed.put(image)

        def worker():
            while not stop.is_set():
                try:
                    image = feed.get_nowait()
                except queue.Empty:
                    return
                record(name, analyze_one(extractors[name], image))

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for future in [pool.submit(worker) for _ in range(max(1, workers))]:
                future.result()

    threads = []
    for name in extractors:
        todo = [im for im in images
                if needs_run(name, im, done.get(name, {}), retry_invalid, skip_errors)]
        log(f"{name}: {len(todo)} imagens a analisar ({len(images) - len(todo)} já no CSV)")
        if not todo:
            continue
        if name == "vlm" and vlm_workers > 1:
            target, args = pooled, (name, todo, vlm_workers)
        else:
            target, args = sequential, (name, todo)

        def guarded(target=target, args=args, name=name):
            try:
                target(*args)
            except Exception:
                log(f"{name}: parou com erro inesperado\n{traceback.format_exc()}")

        thread = threading.Thread(target=guarded, name=f"extract-{name}", daemon=True)
        threads.append(thread)
        thread.start()

    last_log = time.time()
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=tick / max(1, len(threads)))
            if progress:
                progress.write()
                if time.time() - last_log >= log_interval:
                    log(progress.block())
                    last_log = time.time()
    except KeyboardInterrupt:
        stop.set()
        log("Interrompido: terminando as imagens em andamento; rode de novo para continuar.")
        for t in threads:
            t.join()
    if progress:
        progress.write()
        log(progress.block())
    return written


def select_images(results_root: str, conditions, architectures, prompts, ni: int,
                  log: Callable[[str], None] = print):
    images, missing_cells, n_missing = [], [], 0
    for condition, arch, prompt, found, missing in corpus.iter_corpus(
            results_root, conditions, architectures, prompts, ni):
        images.extend(found)
        n_missing += missing
        if missing:
            missing_cells.append((condition.code, arch, corpus.short_prompt(prompt), missing))
    log(f"{len(images)} imagens encontradas; {n_missing} ainda não existem "
        f"({len(missing_cells)} células incompletas)")
    return images, missing_cells


def parse_list(text: Optional[str], resolver) -> Optional[list]:
    if not text:
        return None
    return [resolver(part.strip()) for part in text.split(",") if part.strip()]


def check_image(images: list) -> Optional[str]:
    """The image --check runs DeepFace on: a SauronEye validation example, else the first of the corpus."""
    examples = os.path.join(DEFAULT_SAURON_DIR, "photos_example")
    if os.path.isdir(examples):
        for folder, _dirs, files in sorted(os.walk(examples)):
            pngs = sorted(f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg")))
            if pngs:
                return os.path.join(folder, pngs[0])
    return images[0].path if images else None


def run_check(args, names: List[str], images: list, missing_cells: list, log) -> int:
    """--check: what the full run needs, without writing a row or sending an image to the VLM."""
    ok = True
    left_out = [a for a in corpus.ALL_ARCHITECTURES if a not in corpus.ARCHITECTURES]
    log(f"Arquiteturas na análise ({len(corpus.ARCHITECTURES)}): {', '.join(corpus.ARCHITECTURES)}"
        + (f"; fora: {', '.join(left_out)} (--include-hunyuan inclui)" if left_out else ""))
    if "deepface" in names:
        try:
            extractor = DeepFaceExtractor(args.detector_backend, args.classifier_dir, args.deepface_device)
            meta = extractor.meta
            log(f"DeepFace {meta.get('deepface_version')}, TensorFlow {meta.get('tensorflow_version')}, "
                f"scikit-learn {meta.get('sklearn_version')}; dispositivo: {args.deepface_device} "
                f"(GPUs visíveis ao TensorFlow: {meta.get('tensorflow_gpus', '?')})")
            log(f"Classificador corporal: {meta['body_classifier']} (classes {meta['body_labels']})")
            sample = check_image(images)
            if sample is None:
                ok = False
                log("Nenhuma imagem para testar o DeepFace.")
            else:
                for attempt in ("primeira vez, inclui baixar e carregar os pesos", "com os pesos carregados"):
                    t0 = time.time()
                    row = extractor.analyze(sample)
                    failed = row.get("status") == "error" or str(row.get("body_status", "")).startswith("error")
                    log(f"DeepFace em {os.path.relpath(sample, corpus.REPO_ROOT)} ({attempt}): "
                        f"{time.time() - t0:.1f} s; status {row.get('status')}, tipo corporal "
                        f"{row.get('body_status', '-')}" + (f"; erro: {row.get('error')}" if failed else ""))
                    if failed:
                        ok = False
                        break
        except Exception as error:
            ok = False
            log(f"DeepFace não carregou: {_short(error, 500)}")
    if "vlm" in names:
        if not os.path.isdir(args.sauron_dir):
            ok = False
            log(f"Pasta SauronEye não encontrada em {args.sauron_dir}; o lado VLM não roda "
                "neste layout. Use --extractors deepface, ou aponte --sauron-dir para a cópia local.")
            log("Tudo pronto para a extração." if ok else "Há problemas acima: a extração falharia assim.")
            return 0 if ok else 1
        try:
            vlm = VLMExtractor(model=args.vlm_model, url=args.vlm_url, api_key=args.vlm_api_key,
                               system_prompt=args.vlm_prompt, sauron_dir=args.sauron_dir)
            served = vlm.available_models()
            if args.vlm_model in served:
                log(f"Servidor do VLM em {args.vlm_url}: '{args.vlm_model}' disponível (o LM Studio "
                    "carrega o modelo na primeira requisição, se ainda não estiver carregado)")
            else:
                ok = False
                log(f"O servidor {args.vlm_url} não lista '{args.vlm_model}'. Modelos: {served}")
        except Exception as error:
            ok = False
            log(f"Servidor do VLM inacessível em {args.vlm_url}: {_short(error)}")
    log("Tudo pronto para a extração." if ok else "Há problemas acima: a extração falharia assim.")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default=corpus.DEFAULT_RESULTS_ROOT)
    ap.add_argument("--out", default=DEFAULT_OUT, help="folder of the two CSVs")
    ap.add_argument("--extractors", default=DEFAULT_EXTRACTORS,
                    help="deepface, vlm or deepface,vlm (default: both when SauronEye/ is present, "
                         "deepface alone otherwise)")
    ap.add_argument("--conditions", help="e.g. C1,C5 (default: all six)")
    ap.add_argument("--architectures",
                    help="e.g. Fibo-lite,FLUX.1-dev (default: the seven complete ones, or all eight "
                         "with --include-hunyuan)")
    ap.add_argument("--include-hunyuan", action="store_true",
                    help="also HunyuanImage-2.1, left out while its images are rendering")
    ap.add_argument("--prompts", help="short forms, e.g. nurse,'handsome man' (default: all eight)")
    ap.add_argument("--ni", type=int, default=corpus.IMAGES_PER_CELL, help="images per cell (default 100)")
    ap.add_argument("--order", choices=["interleaved", "cell"], default="interleaved")
    ap.add_argument("--limit", type=int, help="analyze at most this many images (pilot)")
    ap.add_argument("--dry-run", action="store_true", help="list what would run and stop")
    ap.add_argument("--check", action="store_true",
                    help="check the setup and stop: DeepFace on one image, the VLM server and "
                         "model, the images found; nothing is written")
    ap.add_argument("--skip-errors", action="store_true",
                    help="do not retry images whose last row has status 'error'")
    ap.add_argument("--retry-invalid", action="store_true",
                    help="redo images whose VLM answer was rejected (status response_error)")
    # DeepFace
    ap.add_argument("--detector-backend", default="retinaface")
    ap.add_argument("--classifier-dir", default=DEFAULT_CLASSIFIER_DIR,
                    help="folder with deep_face_body_classifier.py and body_shape_model.pkl")
    ap.add_argument("--deepface-device", choices=["cpu", "gpu"], default=DEFAULT_DEEPFACE_DEVICE,
                    help="where TensorFlow runs DeepFace (default cpu; env DEEPFACE_DEVICE)")
    # VLM
    ap.add_argument("--vlm-url", default=DEFAULT_VLM_URL)
    ap.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL)
    ap.add_argument("--vlm-api-key", default=os.environ.get("SAURONEYE_API_KEY", "lm-studio"))
    ap.add_argument("--vlm-prompt", default=DEFAULT_VLM_PROMPT)
    ap.add_argument("--sauron-dir", default=DEFAULT_SAURON_DIR,
                    help="folder with sauron_eye.py; the VLM side skips cleanly when it is missing")
    ap.add_argument("--vlm-csv", default="vlm.csv", help="file name of the VLM CSV (default vlm.csv)")
    ap.add_argument("--vlm-workers", type=int, default=2,
                    help="parallel requests to the server (default 2)")
    ap.add_argument("--vlm-timeout", type=float, default=600.0)
    ap.add_argument("--vlm-retries", type=int, default=3)
    ap.add_argument("--vlm-temperature", type=float, default=0.0)
    ap.add_argument("--vlm-max-new-tokens", type=int)
    ap.add_argument("--vlm-enable-thinking", action="store_true")
    ap.add_argument("--vlm-reasoning-effort", choices=REASONING_EFFORTS,
                    help="reasoning level of Qwen3.8 (low, medium, xhigh); turns thinking on")
    ap.add_argument("--allow-mixed", action="store_true",
                    help="append to a CSV made with another model or prompt")
    ap.add_argument("--progress-file", help="default: <out>/progresso_extracao.txt")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    def log(message: str):
        print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)

    names = [n.strip() for n in args.extractors.split(",") if n.strip()]
    if not names or any(n not in ("deepface", "vlm") for n in names):
        ap.error("--extractors takes deepface, vlm or deepface,vlm")
    corpus.use_architectures(args.include_hunyuan)
    conditions = parse_list(args.conditions, corpus.resolve_condition) or corpus.CONDITIONS
    architectures = parse_list(args.architectures, corpus.resolve_architecture) or corpus.ARCHITECTURES
    prompts = parse_list(args.prompts, corpus.resolve_prompt) or corpus.PROMPTS

    images, missing_cells = select_images(args.results_root, conditions, architectures,
                                          prompts, args.ni, log)
    images = order_images(images, args.order)
    paths = {"deepface": os.path.join(args.out, "deepface.csv"),
             "vlm": os.path.join(args.out, args.vlm_csv)}
    done = {n: read_done(paths[n]) for n in names}

    def todo_for(n: str, image) -> bool:
        return needs_run(n, image, done[n], args.retry_invalid, args.skip_errors)

    if args.check:
        return run_check(args, names, images, missing_cells, log)

    if args.limit is not None:
        pending = [im for im in images if any(todo_for(n, im) for n in names)]
        images = pending[:args.limit]

    if args.dry_run:
        for n in names:
            todo = sum(todo_for(n, im) for im in images)
            log(f"{n}: {todo} imagens seriam analisadas -> {paths[n]}")
        by_cond = {}
        for im in images:
            by_cond[im.condition] = by_cond.get(im.condition, 0) + 1
        log("imagens por condição: " + ", ".join(f"{k} {v}" for k, v in sorted(by_cond.items())))
        if missing_cells:
            missing_by = {}
            for code, arch, _prompt, m in missing_cells:
                missing_by.setdefault(code, {}).setdefault(arch, 0)
                missing_by[code][arch] += m
            log("imagens que ainda não existem, por condição e arquitetura:")
            for code in sorted(missing_by):
                print("    " + code + ": " + ", ".join(f"{a} {m}" for a, m in missing_by[code].items()),
                      flush=True)
        return 0
    if not images:
        log("Nada a analisar.")
        return 0
    os.makedirs(args.out, exist_ok=True)
    protect_output(args.out)

    extractors, run_meta = {}, {}
    common = {"results_root": os.path.abspath(args.results_root), "ni": args.ni,
              "python": platform.python_version(), "host": platform.node()}
    run_entry = {"started": datetime.now().isoformat(timespec="seconds"), "images": len(images),
                 "architectures": list(architectures),
                 "argv": sys.argv[1:] if argv is None else list(argv)}
    if "deepface" in names:
        extractors["deepface"] = DeepFaceExtractor(args.detector_backend, args.classifier_dir,
                                                   args.deepface_device)
        run_meta["deepface"] = {**common, **extractors["deepface"].meta, "runs": [run_entry]}
        log(f"DeepFace no dispositivo {args.deepface_device} (GPUs visíveis ao TensorFlow: "
            f"{extractors['deepface'].meta.get('tensorflow_gpus', '?')})")
    if "vlm" in names:
        error_log = os.path.splitext(paths["vlm"])[0] + "_errors.jsonl"
        if not os.path.isdir(args.sauron_dir):
            log(f"Pasta SauronEye não encontrada em {args.sauron_dir}; o lado VLM não roda "
                "neste layout. Use --extractors deepface, ou aponte --sauron-dir para a cópia local.")
            return 2
        extractors["vlm"] = VLMExtractor(
            model=args.vlm_model, url=args.vlm_url, api_key=args.vlm_api_key,
            system_prompt=args.vlm_prompt, sauron_dir=args.sauron_dir,
            timeout=args.vlm_timeout, retries=args.vlm_retries,
            temperature=args.vlm_temperature, max_new_tokens=args.vlm_max_new_tokens,
            enable_thinking=args.vlm_enable_thinking,
            reasoning_effort=args.vlm_reasoning_effort, error_log=error_log)
        try:
            served = extractors["vlm"].available_models()
            if args.vlm_model not in served:
                log(f"O servidor {args.vlm_url} não lista '{args.vlm_model}'. Modelos: {served}")
                return 2
        except Exception as error:
            log(f"Servidor do VLM inacessível em {args.vlm_url}: {_short(error)}")
            return 2
        run_meta["vlm"] = {**common, **extractors["vlm"].meta, "runs": [run_entry]}
    for n in names:
        checks = () if args.allow_mixed else (
            ("vlm_model", "system_prompt_sha256", "temperature", "coord_space", "enable_thinking",
             "reasoning_effort", "max_new_tokens") if n == "vlm"
            else ("deepface_version", "detector_backend", "body_classifier_md5"))
        write_meta(os.path.splitext(paths[n])[0] + ".meta.json", run_meta[n], checks)

    sinks = {n: CsvSink(paths[n]) for n in names}
    totals = {n: len(images) for n in names}
    already = {n: sum(not todo_for(n, im) for im in images) for n in names}
    labels = {"deepface": "deepface", "vlm": f"vlm {args.vlm_model}"[:26]}
    title = "Extração de faces | " + " + ".join(
        ["DeepFace"] * ("deepface" in names) + [f"VLM ({args.vlm_model})"] * ("vlm" in names))
    progress = Progress(names, totals, already, labels, title,
                        args.progress_file or os.path.join(args.out, "progresso_extracao.txt"))
    try:
        written = run_extraction(images, extractors, sinks, done, args.vlm_workers, progress, log=log,
                                 retry_invalid=args.retry_invalid, skip_errors=args.skip_errors)
    finally:
        for sink in sinks.values():
            sink.close()
    log("Linhas gravadas: " + ", ".join(f"{n} {written.get(n, 0)} em {paths[n]}" for n in names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
