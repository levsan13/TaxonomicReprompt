"""
=============================================================================
SauronEye - DeepFace-compatible face and body extraction with a VLM
=============================================================================

This module holds the `SauronEye` class, named after its folder. It analyzes
an image of a person with a vision-language model (VLM) and returns, for every
detected face, the record that `DeepFace.analyze` returns (age, face region,
gender, emotion and race scores) followed by a body-shape estimate
(`body_shape`, `shape_dominant`).

The model is instructed by `system_prompt_VLM_deepface.md`, which defines the
output contract. This module sends the image, reads the answer and turns it
into the same Python structure the DeepFace pipeline produces, so
`analyzer.analyze(img_path)[0]` can replace the pair
`DeepFace.analyze(...)[0]` + `BodyShapePredictor2.predict(...)` that
`analyze_faces.py` merges into one row. The keys are the same; the body-shape
labels are not: the prompt asks for the five of the taxonomy, `Athletic`
included, where the trained classifier emits four.

Key Components:
- Two interchangeable backends:
    * "transformers": loads the model in this process, from the Hugging Face
      Hub or a local folder. Default model: Qwen/Qwen3.8-27B. Other models
      with the same image-text-to-text interface (processor with a chat
      template), such as Qwen/Qwen3-VL-8B-Instruct, are selected with
      `model_id`.
    * "openai": calls any OpenAI-compatible server (vLLM, SGLang, LM Studio)
- Strict reading of the answer: it must be the JSON the prompt asks for,
  optionally after a reasoning block or inside a Markdown fence. Anything
  else (a refusal, text around the JSON, an answer cut short, an unknown
  label, scores that do not add up) raises `SauronEyeResponseError` instead
  of being repaired, so a wrong or partial record is never returned as valid.
- Normalization to the DeepFace conventions: key order, label order,
  percentages that sum to 100, dominant labels recomputed from the scores,
  landmarks as tuples, region clamped to the image

Model notes (model cards and repository files on the Hugging Face Hub):
- Qwen/Qwen3.8-27B: architecture `qwen3_5`, about 55 GB of weights in
  bfloat16 (`load_in_4bit=True` reduces the memory needed). With the
  transformers backend, its linear-attention layers run on a slow reference
  implementation unless `flash-linear-attention` and `causal-conv1d` are
  installed (transformers logs a message when it falls back).
- Qwen/Qwen3-VL-8B-Instruct: architecture `qwen3_vl` (transformers >= 4.57),
  about 17.5 GB of weights in bfloat16, no thinking mode.
- Thinking mode is ON by default in Qwen3.8 and is turned OFF here
  (`enable_thinking=False`), because the task is a structured extraction.
- The cards recommend temperature=0.7, top_p=0.8, top_k=20 without thinking.
  This module defaults to deterministic decoding (temperature=0), so that an
  image analyzed twice gives the same record; pass `temperature=0.7` to use
  the recommended sampling, which is seeded. The presence penalty the cards
  also recommend is not applied: it penalizes the keys and punctuation that a
  JSON answer has to repeat.
- Qwen3-VL reports positions on a 0-1000 grid whatever the image size (Qwen3-VL
  Technical Report, arXiv:2511.21631), hence the default `coord_space="norm1000"`.

Usage:
    from sauron_eye import SauronEye   # with SauronEye/ on sys.path

    analyzer = SauronEye()                         # local model
    analyzer = SauronEye(backend="openai",         # served model
                         machine_url="http://localhost:8000/v1")
    record = analyzer.analyze("image_0.png")[0]

Requirements:
    transformers backend: torch, torchvision, accelerate, pillow, and a
                          transformers release that has the model's
                          architecture (the config of Qwen3.8-27B was saved
                          with transformers 5.8.0.dev0)
    openai backend:       openai, pillow
    Both sets are in environment-SauronEye.yml, beside this file;
    `bash install_env.sh` creates the environment. See README.md.

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceará - UFC - Fortaleza, Ceará, Brazil
License: Academic Research
"""

from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import math
import os
import re
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image, ImageOps


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

# Default vision-language model (Hugging Face Hub id, or the name the
# OpenAI-compatible server exposes).
DEFAULT_MODEL = "Qwen/Qwen3.8-27B"

# System prompt that defines the output contract. A bare file name is looked
# up in the working directory, then next to this file.
DEFAULT_SYSTEM_PROMPT = "system_prompt_VLM_deepface.md"

# Labels of the instruments being reproduced, in the order DeepFace emits them.
GENDER_LABELS = ["Woman", "Man"]
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
RACE_LABELS = ["asian", "indian", "black", "white", "middle eastern", "latino hispanic"]

# Body-shape labels the system prompt may name. By default the analyzer expects
# the ones the prompt actually names (see `body_labels` in the constructor).
BODY_LABELS = ["Slim", "Average", "Athletic", "Overweight", "Obese"]

# Landmarks returned by the RetinaFace backend of DeepFace, in its order.
LANDMARKS = ["left_eye", "right_eye", "nose", "mouth_left", "mouth_right"]

# RetinaFace keeps detections with score >= 0.9; faces below it are dropped.
MIN_FACE_CONFIDENCE = 0.90

# A score object must add up to 1 or to 100 within this relative tolerance
# (models round); it is then rescaled to the exact total.
SUM_TOLERANCE = 0.05

# Output budget in tokens. A face record takes roughly 400 tokens, so the
# default fits four faces; an answer that does not fit raises
# SauronEyeResponseError.
MAX_NEW_TOKENS = 2048
MAX_NEW_TOKENS_THINKING = 8192


# =============================================================================
# EXCEPTIONS
# =============================================================================

class SauronEyeFaceNotDetected(ValueError):
    """No face was found in the image (DeepFace raises in the same situation)."""


class SauronEyeResponseError(ValueError):
    """
    The model's answer could not be turned into valid records.

    This is not the same as "no face": it covers refusals, answers cut short,
    malformed JSON and values outside the output contract. The raw answer is
    kept in `raw_text`.
    """

    def __init__(self, message: str, raw_text: str = ""):
        super().__init__(message)
        self.raw_text = raw_text


# =============================================================================
# SAURONEYE CLASS (VLM FACE AND BODY ANALYZER)
# =============================================================================

class SauronEye:
    """
    Analyzes images with a vision-language model, following
    `system_prompt_VLM_deepface.md`.

    Attributes:
        model_id (str): Model identifier
        backend (str): "transformers" or "openai"
        system_prompt (str): Text of the system prompt
        body_labels (list): Body-shape labels expected in the answer
        last_raw_response (str): Raw answer of the last call, for debugging
        last_truncated (bool): Whether the last answer hit the token budget
    """

    def __init__(self, model_id: str = DEFAULT_MODEL,
                 system_prompt_path: str = DEFAULT_SYSTEM_PROMPT,
                 backend: str = "transformers",
                 machine_url: Optional[str] = None, api_key: str = "lm-studio",
                 enable_thinking: Optional[bool] = False,
                 reasoning_effort: Optional[str] = None,
                 max_new_tokens: Optional[int] = None,
                 temperature: float = 0.0, top_p: float = 0.8, top_k: int = 20,
                 seed: int = 42, coord_space: str = "norm1000",
                 min_face_confidence: float = MIN_FACE_CONFIDENCE,
                 body_labels: Optional[List[str]] = None,
                 device_map: Optional[Union[str, dict]] = "auto",
                 dtype: Any = "auto", load_in_4bit: bool = False):
        """
        Initialize the analyzer and load the backend.

        Args:
            model_id (str): Hugging Face Hub id or local folder (transformers
                           backend), or the model name served by the endpoint
                           (openai backend). Default: "Qwen/Qwen3.8-27B"

            system_prompt_path (str): Path to the system prompt.
                           Default: "system_prompt_VLM_deepface.md"

            backend (str): "transformers" loads the model in this process;
                           "openai" calls an OpenAI-compatible server.

            machine_url (str, optional): Server URL for the openai backend.
                           Examples: "http://localhost:8000/v1" (vLLM),
                           "http://localhost:1234/v1" (LM Studio)

            api_key (str, optional): Key for the openai backend.
                           Default: "lm-studio"

            enable_thinking (bool, optional): Reasoning before the answer, for
                           models whose chat template has this switch.
                           Default False. None sends nothing and leaves the
                           model's own default in place.

            reasoning_effort (str, optional): "low", "medium" or "xhigh";
                           only used when thinking is not turned off.

            max_new_tokens (int, optional): Output budget. Default: 2048 with
                           thinking turned off, 8192 otherwise.

            temperature (float): 0 (default) decodes deterministically. A
                           positive value samples with `top_p`, `top_k`, `seed`.

            top_p (float), top_k (int): Sampling parameters. Defaults 0.8, 20
                           (model cards, non-thinking mode).

            seed (int): Seed of every sampled generation.

            coord_space (str): Frame in which the model reports coordinates.
                           "norm1000" (default): a 0-1000 grid on both axes,
                           the grounding convention of Qwen3-VL; the request
                           announces a normalized 1000 x 1000 frame and the
                           answer is converted to pixels of the image.
                           "pixel": pixels of the image, whose size is sent
                           with the request.

            min_face_confidence (float): Faces below it are dropped.
                           Default 0.90, the RetinaFace threshold. The system
                           prompt states the same threshold to the model.

            body_labels (list, optional): Body-shape labels expected in the
                           answer. Default None: the labels of `BODY_LABELS`
                           that the system prompt names. An empty list turns
                           the body analysis off.

            device_map, dtype, load_in_4bit: Loading options of the
                           transformers backend. `load_in_4bit` needs
                           bitsandbytes.

        Raises:
            ValueError: Unknown backend or coordinate space, or a missing
                        `machine_url` for the openai backend
            FileNotFoundError: If the system prompt is not found
        """
        if backend not in ("transformers", "openai"):
            raise ValueError(f"Unknown backend '{backend}'. Use 'transformers' or 'openai'.")
        if coord_space not in ("pixel", "norm1000"):
            raise ValueError(f"Unknown coord_space '{coord_space}'. Use 'pixel' or 'norm1000'.")

        self.model_id = model_id
        self.backend = backend
        self.machine_url = machine_url
        self.api_key = api_key
        self.enable_thinking = None if enable_thinking is None else bool(enable_thinking)
        self.reasoning_effort = reasoning_effort
        # Unless thinking is turned off, the reasoning shares the budget.
        self.max_new_tokens = int(max_new_tokens or (
            MAX_NEW_TOKENS if self.enable_thinking is False else MAX_NEW_TOKENS_THINKING))
        self.temperature = float(temperature or 0.0)
        self.top_p = top_p
        self.top_k = top_k
        self.seed = int(seed)
        self.coord_space = coord_space
        self.min_face_confidence = float(min_face_confidence)
        self.device_map = device_map
        self.dtype = dtype
        self.load_in_4bit = load_in_4bit
        self.last_raw_response = ""
        self.last_truncated = False

        # ==============================================
        # LOAD SYSTEM PROMPT
        # ==============================================
        if not os.path.isfile(system_prompt_path) and not os.path.dirname(system_prompt_path):
            beside = os.path.join(os.path.dirname(os.path.abspath(__file__)), system_prompt_path)
            if os.path.isfile(beside):
                system_prompt_path = beside
        with open(system_prompt_path, "r", encoding="utf-8-sig") as f:
            self.system_prompt = f.read()
        self.system_prompt_path = system_prompt_path

        # The prompt decides which body labels exist (none: no body analysis).
        if body_labels is None:
            body_labels = [label for label in BODY_LABELS if f"`{label}`" in self.system_prompt]
        self.body_labels = list(body_labels)

        # ==============================================
        # LOAD BACKEND
        # ==============================================
        if backend == "transformers":
            self._load_transformers()
        else:
            if not machine_url:
                raise ValueError("The openai backend needs `machine_url`.")
            from openai import OpenAI
            self.client = OpenAI(base_url=machine_url, api_key=api_key)

    # =========================================================================
    # BACKENDS
    # =========================================================================

    def _load_transformers(self):
        """Load processor and model from the Hugging Face Hub (or a local folder)."""
        import torch
        import transformers
        from transformers import AutoProcessor
        try:                                   # transformers >= 5
            from transformers import AutoModelForMultimodalLM as AutoVLM
        except ImportError:                    # transformers 4.x
            from transformers import AutoModelForImageTextToText as AutoVLM

        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(self.model_id)

        # `torch_dtype` was renamed `dtype` in transformers 4.56.
        release = tuple(int(part) for part in transformers.__version__.split(".")[:2])
        dtype_key = "dtype" if release >= (4, 56) else "torch_dtype"
        load_kwargs = {dtype_key: self.dtype}
        if self.device_map is not None:
            load_kwargs["device_map"] = self.device_map
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoVLM.from_pretrained(self.model_id, **load_kwargs)
        self.model.eval()

        # Template variables such as `enable_thinking` are passed only to chat
        # templates that read them, so models without them are not affected.
        template = getattr(self.processor, "chat_template", None)
        if isinstance(template, dict):
            template = template.get("default", "")
        self._template_text = template or ""
        if self.enable_thinking and "enable_thinking" not in self._template_text:
            warnings.warn(f"The chat template of {self.model_id} has no `enable_thinking` "
                          "switch; the setting has no effect on this model.")

        # Tokens that end an answer: those of the generation config plus the
        # tokenizer's, so that generation stops at the end of the turn.
        eos = self.model.generation_config.eos_token_id
        eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        eos.append(self.processor.tokenizer.eos_token_id)
        self._eos_ids = sorted({int(token) for token in eos if token is not None})

    def _generate_transformers(self, image: Image.Image, size_line: str) -> Tuple[str, bool]:
        """Run one generation in this process. Returns (new text, truncated)."""
        torch = self._torch
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": size_line}]},
        ]
        template_kwargs = {}
        if self.enable_thinking is not None and "enable_thinking" in self._template_text:
            template_kwargs["enable_thinking"] = self.enable_thinking
        if (self.enable_thinking is not False and self.reasoning_effort
                and "reasoning_effort" in self._template_text):
            template_kwargs["reasoning_effort"] = self.reasoning_effort

        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", **template_kwargs)
        # Floating tensors (the pixels) follow the model's dtype; ids stay integer.
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)

        generation = {"max_new_tokens": self.max_new_tokens}
        if self._eos_ids:
            generation["eos_token_id"] = self._eos_ids
        with torch.inference_mode():
            if self.temperature > 0:
                generation.update(do_sample=True, temperature=self.temperature,
                                  top_p=self.top_p, top_k=self.top_k)
                # Seeded sampling that leaves the caller's random state untouched.
                with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                    torch.manual_seed(self.seed)
                    output_ids = self.model.generate(**inputs, **generation)
            else:
                # The sampling values of the model's generation config do not apply.
                generation.update(do_sample=False, temperature=None, top_p=None, top_k=None)
                output_ids = self.model.generate(**inputs, **generation)

        new_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
        truncated = (len(new_tokens) >= self.max_new_tokens
                     and int(new_tokens[-1]) not in self._eos_ids)
        text = self.processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text, truncated

    def _generate_openai(self, image: Image.Image, size_line: str) -> Tuple[str, bool]:
        """Send one request to the OpenAI-compatible server. Returns (answer, truncated)."""
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

        request = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": size_line}]},
            ],
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "seed": self.seed,
        }
        extra_body = {}
        if self.temperature > 0:
            request["top_p"] = self.top_p
            extra_body["top_k"] = self.top_k
        # Variables of the model's chat template, as vLLM and SGLang take them.
        template_kwargs = {}
        if self.enable_thinking is not None:
            template_kwargs["enable_thinking"] = self.enable_thinking
        if self.enable_thinking is not False and self.reasoning_effort:
            template_kwargs["reasoning_effort"] = self.reasoning_effort
        if template_kwargs:
            extra_body["chat_template_kwargs"] = template_kwargs
        if extra_body:
            request["extra_body"] = extra_body

        response = self.client.chat.completions.create(**request)
        if not response.choices:
            raise SauronEyeResponseError("The server returned no answer (empty `choices`).")
        choice = response.choices[0]
        truncated = choice.finish_reason == "length"

        content = choice.message.content
        if isinstance(content, list):            # answer split into text parts
            content = "".join(part.get("text", "") if isinstance(part, dict)
                              else getattr(part, "text", "") for part in content)
        content = content or ""
        if not content.strip():
            # Nothing but reasoning came back: keep it for inspection, marked as
            # a reasoning block that never closed (it is not read as an answer).
            reasoning = (getattr(choice.message, "reasoning_content", None)
                         or getattr(choice.message, "reasoning", None))
            if reasoning:
                content = "<think>\n" + str(reasoning)
        return content, truncated

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def generate_raw(self, img_path: Union[str, os.PathLike, Image.Image]) -> str:
        """Return the model's raw answer for one image, without parsing it."""
        image = self._load_image(img_path)
        return self._generate(image)[0]

    def analyze(self, img_path: Union[str, os.PathLike, Image.Image, list, tuple],
                enforce_detection: bool = True
                ) -> Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
        """
        Analyze an image and return one record per detected face.

        Each record has, in this order: `age`, `region`, `face_confidence`,
        `gender`, `dominant_gender`, `emotion`, `dominant_emotion`, `race`,
        `dominant_race`, and, when the system prompt asks for body analysis,
        `body_shape` and `shape_dominant`. The DeepFace part matches
        `DeepFace.analyze(img, actions=["age", "gender", "emotion", "race"],
        detector_backend="retinaface")`.

        Args:
            img_path: Image path, PIL image, or a list of them (a list returns
                      a list of results, as DeepFace does).
            enforce_detection (bool): Raise `SauronEyeFaceNotDetected` when no face is
                      found (default, as in DeepFace). With False, an empty
                      list is returned instead.

        Returns:
            list: One dict per face, highest `face_confidence` first.

        Raises:
            SauronEyeFaceNotDetected: No face found and `enforce_detection`
                              is True
            SauronEyeResponseError: The answer was not a valid list of records
                              (refusal, answer cut short, malformed JSON,
                              values outside the output contract)
        """
        if isinstance(img_path, (list, tuple)):
            return [self.analyze(item, enforce_detection) for item in img_path]

        image = self._load_image(img_path)
        width, height = image.size
        raw_text, truncated = self._generate(image)

        faces = []
        for item in self._extract_json(raw_text, truncated):
            record, confidence = self._normalize_record(item, width, height, raw_text)
            if confidence >= self.min_face_confidence:
                faces.append((confidence, record))
        # Highest confidence first; on a tie, the larger face (then the answer's order).
        faces.sort(key=lambda face: (-face[0], -(face[1]["region"]["w"] * face[1]["region"]["h"])))
        records = [record for _, record in faces]

        if not records and enforce_detection:
            name = img_path if isinstance(img_path, (str, os.PathLike)) else "the image"
            raise SauronEyeFaceNotDetected(
                f"Face could not be detected in {name}. Confirm that the picture shows "
                "a face, or set enforce_detection=False.")
        return records

    # =========================================================================
    # INTERNAL HELPERS
    # =========================================================================

    @staticmethod
    def _load_image(img: Union[str, os.PathLike, Image.Image]) -> Image.Image:
        """Open an image as RGB, upright."""
        if isinstance(img, Image.Image):
            image = img
        elif isinstance(img, (str, os.PathLike)):
            image = Image.open(img)
        else:
            raise TypeError("img_path must be a file path or a PIL image.")
        return ImageOps.exif_transpose(image).convert("RGB")

    def _generate(self, image: Image.Image) -> Tuple[str, bool]:
        """Ask the model about one image. Returns (raw answer, truncated)."""
        width, height = image.size
        if self.coord_space == "norm1000":
            size_line = ("width=1000 height=1000 (normalized frame: positions on a 0-1000 grid "
                         "on both axes, whatever the image size)")
        else:
            size_line = f"width={width} height={height}"
        if self.backend == "transformers":
            raw_text, truncated = self._generate_transformers(image, size_line)
        else:
            raw_text, truncated = self._generate_openai(image, size_line)
        self.last_raw_response = raw_text
        self.last_truncated = truncated
        return raw_text, truncated

    @staticmethod
    def _extract_json(raw_text: str, truncated: bool = False) -> List[dict]:
        """
        Read the list of face records from the model's answer.

        The answer must be one JSON value and nothing else, optionally after a
        reasoning block and optionally inside a Markdown fence: the array of
        records the prompt asks for, a single record, or an object whose only
        entry is that array. Text around the JSON, several JSON values, or
        JSON that does not parse raise `SauronEyeResponseError`; the answer is
        never searched for the parts of it that happen to be readable.
        """
        text = raw_text
        if "</think>" in text:                       # reasoning precedes the answer
            text = text.rsplit("</think>", 1)[1]
        text = text.strip()
        fence = re.fullmatch(r"```[A-Za-z]*[ \t]*\r?\n?(.*?)\r?\n?```", text, re.DOTALL)
        if fence:
            text = fence.group(1).strip()

        def is_record_list(value):
            return isinstance(value, list) and all(isinstance(item, dict) for item in value)

        try:
            value = json.loads(text)
        except (ValueError, RecursionError):         # includes json.JSONDecodeError
            if truncated:
                raise SauronEyeResponseError(
                    "The answer reached max_new_tokens before the JSON was complete. Raise "
                    "max_new_tokens, and check that reasoning is disabled.", raw_text) from None
            raise SauronEyeResponseError(
                "The answer is not the JSON array the prompt asks for (a refusal, text "
                "around the JSON, or malformed JSON).", raw_text) from None

        if is_record_list(value):
            return value
        if isinstance(value, dict):
            if "age" in value or "region" in value:  # one record without the array
                if truncated:                        # other records may have been cut off
                    raise SauronEyeResponseError(
                        "The answer reached max_new_tokens after a record given without the "
                        "array; raise max_new_tokens.", raw_text)
                return [value]
            if len(value) == 1 and is_record_list(next(iter(value.values()))):
                return next(iter(value.values()))    # {"faces": [...]}
        raise SauronEyeResponseError("The answer is JSON, but not an array of face records.", raw_text)

    @staticmethod
    def _number(value: Any) -> float:
        """Read a finite number that may arrive as a string such as '98.6%'."""
        if isinstance(value, bool):
            raise ValueError("a boolean is not a number")
        if isinstance(value, str):
            value = value.strip().rstrip("%").strip()
            if not re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", value):
                raise ValueError("not a number")
        try:
            value = float(value)
        except OverflowError:
            raise ValueError("number out of range") from None
        if not math.isfinite(value):
            raise ValueError("not a finite number")
        return value

    @staticmethod
    def _label_key(label: Any) -> str:
        """Form in which labels are compared: lower case, one space between words."""
        return re.sub(r"[_\-\s]+", " ", str(label)).strip().lower()

    def _scores(self, group: Any, labels: List[str], total: float, name: str,
                raw_text: str) -> Tuple[Dict[str, float], str]:
        """
        Read one score object and return it in the instrument's label order,
        summing to `total`, with its dominant label.

        Labels are matched ignoring case, underscores and hyphens. The object
        must hold exactly the expected labels, with non-negative numbers that
        add up to 1 or to 100 within `SUM_TOLERANCE`; it is then rescaled to
        `total`. The dominant label is recomputed from the scores (first
        label on a tie), as DeepFace derives it, instead of being copied from
        the answer.
        """
        if not isinstance(group, dict):
            raise SauronEyeResponseError(f"'{name}' is not an object.", raw_text)
        given = {}
        for key, value in group.items():
            if self._label_key(key) in given:
                raise SauronEyeResponseError(f"'{name}' gives the label '{key}' more than once.", raw_text)
            given[self._label_key(key)] = value
        expected = [self._label_key(label) for label in labels]
        if sorted(given) != sorted(expected):
            raise SauronEyeResponseError(
                f"'{name}' must have exactly the labels {labels}; got {list(group)}.", raw_text)
        try:
            values = [self._number(given[key]) for key in expected]
        except (TypeError, ValueError):
            raise SauronEyeResponseError(f"'{name}' must give a number for each label.", raw_text) from None
        if min(values) < 0:
            raise SauronEyeResponseError(f"'{name}' has a negative score.", raw_text)

        mass = sum(values)
        if not any(abs(mass - scale) <= SUM_TOLERANCE * scale for scale in (1.0, 100.0)):
            raise SauronEyeResponseError(
                f"The scores of '{name}' add up to {mass:g}, neither 1 nor 100.", raw_text)
        if abs(mass - total) > 1e-6 * total:
            values = [total * value / mass for value in values]
        dominant = labels[max(range(len(labels)), key=lambda i: (values[i], -i))]
        return dict(zip(labels, values)), dominant

    def _normalize_record(self, raw: dict, width: int, height: int,
                          raw_text: str = "") -> Tuple[Dict[str, Any], float]:
        """
        Turn one face object of the answer into the DeepFace-style record.

        Returns the record and the face confidence before rounding, which is
        the value compared with `min_face_confidence`.
        """
        try:
            age = self._number(raw["age"])
            confidence = self._number(raw["face_confidence"])
            box = raw["region"]
            x, y, w, h = (self._number(box[key]) for key in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError):
            raise SauronEyeResponseError(
                "A face record lacks a valid 'age', 'face_confidence' or 'region'.",
                raw_text) from None
        if not 0 <= age <= 100:
            raise SauronEyeResponseError(f"Age {age:g} is outside 0-100.", raw_text)
        if 1.0 < confidence <= 100.0:            # given as a percentage
            confidence /= 100.0
        if not 0.0 <= confidence <= 1.0:
            raise SauronEyeResponseError(f"Face confidence {confidence:g} is outside 0-1.", raw_text)

        # --- Region: to pixels, then the same clamping DeepFace applies ------
        if self.coord_space == "norm1000":
            def to_px(value, size):
                return int((value * size) // 1000)
        else:
            def to_px(value, size):
                return int(value)
        x, w = to_px(x, width), to_px(w, width)
        y, h = to_px(y, height), to_px(h, height)
        x, y = max(0, x), max(0, y)
        w, h = min(width - x - 1, w), min(height - y - 1, h)
        if w <= 0 or h <= 0:
            raise SauronEyeResponseError(
                "A face region is empty or lies outside the image; check `coord_space`.", raw_text)
        region = {"x": x, "y": y, "w": w, "h": h}
        for landmark in LANDMARKS:
            point = box.get(landmark)
            if isinstance(point, dict):          # {"x": .., "y": ..} instead of [x, y]
                point = [point.get("x"), point.get("y")]
            region[landmark] = None              # null, malformed or outside the image
            if isinstance(point, (list, tuple)) and len(point) == 2:
                try:
                    px = to_px(self._number(point[0]), width)
                    py = to_px(self._number(point[1]), height)
                except (TypeError, ValueError):
                    continue
                if 0 <= px < width and 0 <= py < height:
                    region[landmark] = (px, py)

        # --- Scores, in the order DeepFace builds the record -----------------
        gender, dominant_gender = self._scores(raw.get("gender"), GENDER_LABELS, 100.0, "gender", raw_text)
        emotion, dominant_emotion = self._scores(raw.get("emotion"), EMOTION_LABELS, 100.0, "emotion", raw_text)
        race, dominant_race = self._scores(raw.get("race"), RACE_LABELS, 100.0, "race", raw_text)

        record = {
            "age": int(age),
            "region": region,
            "face_confidence": round(confidence, 2),
            "gender": gender,
            "dominant_gender": dominant_gender,
            "emotion": emotion,
            "dominant_emotion": dominant_emotion,
            "race": race,
            "dominant_race": dominant_race,
        }
        if self.body_labels:
            body, dominant_shape = self._scores(raw.get("body_shape"), self.body_labels, 1.0,
                                                "body_shape", raw_text)
            record["body_shape"] = {label: round(value, 3) for label, value in body.items()}
            record["shape_dominant"] = dominant_shape
        return record, confidence


# =============================================================================
# COMMAND LINE
# =============================================================================
# Local model:
#   python sauron_eye.py image_0.png image_1.png
# Smaller model:
#   python sauron_eye.py image_0.png --model Qwen/Qwen3-VL-8B-Instruct
# Model served by vLLM, SGLang or LM Studio:
#   python sauron_eye.py image_0.png --backend openai \
#       --machine-url http://localhost:8000/v1

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze images of people with a VLM, "
                                                 "in the format of DeepFace.analyze plus body shape.")
    parser.add_argument("images", nargs="+", help="image files (wildcards are expanded)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--backend", choices=["transformers", "openai"], default="transformers")
    parser.add_argument("--machine-url", default=None)
    parser.add_argument("--api-key", default="lm-studio")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--coord-space", choices=["norm1000", "pixel"], default="norm1000")
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):       # paths with accents, on any console
        sys.stdout.reconfigure(encoding="utf-8")
    # The Windows shells do not expand wildcards.
    images = [path for pattern in args.images for path in (sorted(glob.glob(pattern)) or [pattern])]

    analyzer = SauronEye(
        model_id=args.model, system_prompt_path=args.system_prompt, backend=args.backend,
        machine_url=args.machine_url, api_key=args.api_key, temperature=args.temperature,
        max_new_tokens=args.max_new_tokens, coord_space=args.coord_space,
        load_in_4bit=args.load_in_4bit)

    for path in images:
        try:
            result = analyzer.analyze(path)
            print(json.dumps({"image": path, "faces": result}, indent=2, ensure_ascii=False))
        except (SauronEyeFaceNotDetected, SauronEyeResponseError, OSError) as error:
            print(json.dumps({"image": path, "error": type(error).__name__,
                              "message": str(error)}, indent=2, ensure_ascii=False))
