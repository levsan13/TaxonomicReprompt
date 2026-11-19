# SauronEye — VLM-Based Face and Body Extraction

This folder, `SauronEye/`, holds a **candidate replacement for the image-side extraction** of TaxonomicReprompt. Each arm's own `analyze_faces.py`, like the corpus extraction in `Analysis/`, builds one row per image from two instruments: `DeepFace.analyze(...)[0]` for age, gender, emotion and race, and `BodyShapePredictor2.predict(...)` for body shape. `SauronEye`, the class in `sauron_eye.py`, asks one vision-language model (VLM) for the same row.

> **Status: candidate, and the second instrument of the corpus analysis.** `Analysis/analyze_faces.py` imports the class from this folder (`--sauron-dir`), sends every image of the corpus to a served model with `system_prompt_VLM_deepface_v2.md` and writes `vlm.csv` beside DeepFace's `deepface.csv`. DeepFace stays the instrument of record, and the protocol still pins it at `0.0.100`. From 14 to 20 October 2026 it read the whole corpus on the GPU host, 38,400 images, with `qwen/qwen3.8-27b` on LM Studio, about 13 s per image: 37,674 records, 698 images with no face and 28 rejected answers (see [`Analysis/README.md`](../Analysis/README.md)), with reasoning at `xhigh`, confirmed on the host. Before that, two runs with real weights, both on the lab's LM Studio server and both with the first prompt, and one set of human labels:
> - **5 October 2026, smoke test** — five images, `qwen3-vl-8b-instruct`: the path works, but the answers carried values from the prompt's example record (see *First run with real weights*).
> - **6 October 2026, four models against DeepFace** — thirteen images: `qwen/qwen3.8-27b` gave a valid answer for all thirteen, put the face box where RetinaFace puts it (median IoU 0.92) and matched DeepFace's emotion on 11; `qwen3-vl-32b-instruct` was also always valid; the two 8B models had a third of their answers rejected (see *Four models against DeepFace*).
> - **6 October 2026, both instruments against a person** — one rater labeled the same thirteen images by hand, blind to the prompt and to every instrument, with `human_review.py`. No instrument erred on gender. On emotion DeepFace erred on 6 of 13 and the majority of the four VLMs on 1; on race and age the VLMs also erred less; on body shape DeepFace's classifier erred toward heavier classes and the VLMs toward lighter ones. `qwen3-vl-32b-instruct` was never worse than DeepFace on any attribute (see *Against human labels*).
>
> None of this is the validation yet. With thirteen images and one rater every interval overlaps the others, and those runs used the first prompt, whose example leaked into the answers. The v2 prompt has no validation report in the repository yet (`bash Analysis/run_analysis.sh validar` runs one on the same thirteen images). These are a first error estimate, too small to choose an instrument by.

![Audit pipeline: taxonomies.json fixes T; an LLM controller or the deterministic draw writes reprompt.json, where JSD(P_inj‖T) is read; the diffusion model renders the images; face detection writes DataFrame_per_prompt.csv, where JSD(P_out‖T), R(d) and Adh(d) are read](../figures/readme/pipeline.png)

*Figure 2 of the manuscript ([`figures/pipeline.pdf`](../figures/pipeline.pdf)). `SauronEye` is a candidate for the "Face Detection / Face Recognition" box: it would write the same `DataFrame_<prompt>.csv` row, so everything read after that box — `JSD(P_out ‖ T)`, `R(d)` and `Adh(d)` — would carry its error instead of DeepFace's and the body-shape classifier's.*

---

## Files

| File | Role |
|------|------|
| `sauron_eye.py` | The `SauronEye` class and its command line: sends an image to the model, reads the answer strictly, and returns DeepFace-style records. |
| `system_prompt_VLM_deepface.md` | The output contract the model is instructed with: one JSON record per detected face. |
| `system_prompt_VLM_deepface_v2.md` | The same contract, with the example record replaced by a template that holds no values, so the model has none to copy. The prompt of the corpus reading (`Analysis/analyze_faces.py`) and of `run_analysis.sh validar`; the first one is unchanged, so the runs of 5–6 October stay reproducible. |
| `validate_sauron_eye.py` | Runs `SauronEye` with the real weights on a sample of images and writes a report; optional comparison with the DeepFace tables. |
| `environment-SauronEye.yml` | The conda environment. **A copy of the file at the repository root** (byte-identical); edit the two together. |
| `install_env.sh` | Creates that environment from the `.yml` in this folder and checks it. |
| `photos_example/` | Thirteen generated images for trying the analyzer, in the corpus layout the validator reads: `Generate_an_image_of_a_beautiful_woman/` (`0`, `2`, `55`, `61`, `81`) and `Generate_an_image_of_a_handsome_man/` (`0`, `1`, `3`, `8`, `19`, `33`, `34`, `38`), 1328 × 1328, with a `DataFrame_<prompt>.csv` beside each folder. All of it comes from one cell of the earlier corpus — Qwen-Image-2512, Timeline with `gpt-oss-20b` — and the CSVs are the rows `analyze_faces.py` wrote for that cell's 500 images, DeepFace plus the body-shape classifier. Committed and published (see *Notes*). |
| `vlm_validation/20261006_quatro_modelos/` | The four-model run of 6 October 2026: `comparacao.md` (image by image, models against DeepFace and against each other), `summary.md` and `records.jsonl` of each of its two invocations, and their logs. |
| `human_review.py` | Labeling by hand in the terminal, then the error of DeepFace and of each VLM against those labels. |
| `human_review/` | Its output: `labels_Sergio_Levy.csv`, the thirteen images labeled on 6 October 2026, and `report_20261006_163843.md`, the error report built from them. |

A validator run adds `__pycache__/`, untracked, and a new folder under `vlm_validation/` (see *Notes*).

---

## Setup

```bash
bash install_env.sh                # creates the SauronEye environment; one that already exists is left as it is
bash install_env.sh --atualizar    # updates an environment that already exists
conda activate SauronEye
```

`conda env create -f environment-SauronEye.yml` does the same without the final check, and so does `bash install_envs.sh SauronEye` from the repository root, which reads the root copy of the file. The root installer does not create this environment unless it is named: `SauronEye` is outside its default set.

The environment is separate from the generation one (`diffusers`), which it leaves untouched:

| Package | Why |
|---|---|
| Python 3.10, `torch==2.8.0`, `torchvision==0.23.0` | The CUDA 12.8 wheels, as in the other GPU environments; the RTX Pro 6000 Blackwell needs them |
| `transformers==5.18.0` | The release the analyzer was exercised with. `Qwen/Qwen3-VL-8B-Instruct` alone also runs on 4.57 |
| `accelerate`, `huggingface-hub`, `pillow` | Loading with `device_map`, the weight sizes the validator reads from the Hub, images |
| `openai` | The `openai` backend |
| `bitsandbytes>=0.46.0` | `load_in_4bit` |
| `flash-linear-attention` | Only `Qwen/Qwen3.8-27B` uses it: without it the linear-attention layers run on a reference implementation, correct and much slower |

`causal-conv1d`, also optional and for Qwen3.8 only, is distributed as source and compiles against the installed torch, so it is not in the file: `pip install causal-conv1d` once the environment exists. The first run downloads the weights to the Hugging Face cache — about 17.5 GB for `Qwen/Qwen3-VL-8B-Instruct`, 55.6 GB for `Qwen/Qwen3.8-27B`.

---

## Usage

### In Python

```python
import sys
sys.path.insert(0, "SauronEye")         # the path to this folder from where the script runs
from sauron_eye import SauronEye, SauronEyeFaceNotDetected, SauronEyeResponseError

analyzer = SauronEye(model_id="Qwen/Qwen3-VL-8B-Instruct")

try:
    row = analyzer.analyze(img_path)[0]     # one record per face, highest face_confidence first
except SauronEyeFaceNotDetected:
    ...                                     # no face: what DeepFace reports by raising ValueError
except SauronEyeResponseError as error:
    ...                                     # the answer was rejected; error.raw_text holds it
```

The folder has no `__init__.py`. From the repository root, `from SauronEye.sauron_eye import SauronEye` also works. Either way the system prompt is found beside the module, whatever the working directory.

A record, for one face in a 1024 × 1024 image:

```python
{"age": 34,
 "region": {"x": 412, "y": 180, "w": 196, "h": 254,
            "left_eye": (548, 282), "right_eye": (463, 280), "nose": (507, 334),
            "mouth_left": (541, 376), "mouth_right": (471, 375)},
 "face_confidence": 0.99,
 "gender": {"Woman": 98.6, "Man": 1.4}, "dominant_gender": "Woman",
 "emotion": {"angry": 0.4, "disgust": 0.1, "fear": 0.3, "happy": 71.5, "sad": 1.2, "surprise": 0.9, "neutral": 25.6},
 "dominant_emotion": "happy",
 "race": {"asian": 2.1, "indian": 6.4, "black": 1.3, "white": 22.8, "middle eastern": 14.9, "latino hispanic": 52.5},
 "dominant_race": "latino hispanic",
 "body_shape": {"Slim": 0.118, "Average": 0.612, "Athletic": 0.201, "Overweight": 0.058, "Obese": 0.011},
 "shape_dominant": "Average"}
```

| Call | Result |
|---|---|
| `analyze(img)` | A list of records; `img` is a path or a PIL image |
| `analyze([img1, img2])` | A list of lists, as DeepFace returns for a list |
| `analyze(img, enforce_detection=False)` | `[]` instead of `SauronEyeFaceNotDetected` when no face is found |
| `generate_raw(img)` | The model's raw answer, unparsed |
| `last_raw_response`, `last_truncated` | The raw answer of the last call, and whether it hit the token budget |

Both exceptions are `ValueError`s. They are different outcomes and must stay different in an extraction: `SauronEyeFaceNotDetected` is "no face"; `SauronEyeResponseError` is "no usable answer" — a refusal, text around the JSON, an answer cut by the token budget, an unknown label, scores that do not add up. A partial answer is never repaired into a record.

### Command line

```bash
python sauron_eye.py image_0.png image_1.png                              # local model, Qwen/Qwen3.8-27B
python sauron_eye.py image_0.png --model Qwen/Qwen3-VL-8B-Instruct        # the smaller model
python sauron_eye.py image_0.png --backend openai \
    --machine-url http://localhost:8000/v1                                # a model served by vLLM, SGLang or LM Studio
```

Each image prints one JSON object: `{"image", "faces"}`, or `{"image", "error", "message"}` when no face was found or the answer was rejected. The other options are `--system-prompt`, `--api-key`, `--temperature`, `--max-new-tokens`, `--coord-space` and `--load-in-4bit`.

### A served model

With `--backend openai` nothing is loaded in the process: the image goes to an OpenAI-compatible server, so the command needs only `openai` and `pillow`, not torch, and runs from any machine that reaches the server. For the lab's LM Studio server:

```bash
python sauron_eye.py photos_example/Generate_an_image_of_a_beautiful_woman/0.png --backend openai \
    --machine-url http://172.18.254.2:1234/v1 --model qwen/qwen3.8-27b
```

`--model` is the name the server exposes, which `curl http://172.18.254.2:1234/v1/models` lists. On 6 October 2026 its vision models were `qwen/qwen3.8-27b`, `qwen3-vl-32b-instruct`, `qwen/qwen3-vl-8b-instruct`, `qwen3-vl-8b-thinking`, `qwen/qwen3-vl-8b` and `qwen/qwen3-vl-4b`; the 8B instruct model had been listed as `qwen3-vl-8b-instruct` the day before, so check the list before a run. `qwen3-vl-8b-thinking` cannot answer without reasoning: pass `--enable-thinking`, which also raises the token budget to 8,192. The address is on the lab's network; replace it with your own server's. The default `--api-key`, `lm-studio`, is what LM Studio expects. In PowerShell write the command on one line: the backslash does not continue it there.

### Constructor

| Parameter | Default | Meaning |
|---|---|---|
| `model_id` | `"Qwen/Qwen3.8-27B"` | Hub id or local folder (`transformers`), or the name the server exposes (`openai`) |
| `system_prompt_path` | `"system_prompt_VLM_deepface.md"` | A bare name is looked up in the working directory, then beside the module |
| `backend` | `"transformers"` | `"transformers"` loads the model in the process; `"openai"` calls an OpenAI-compatible server |
| `machine_url`, `api_key` | `None`, `"lm-studio"` | Server of the `openai` backend; `machine_url` is required there |
| `enable_thinking` | `False` | Reasoning before the answer, for chat templates that have the switch. `None` leaves the model's own default |
| `reasoning_effort` | `None` | `"low"`, `"medium"` or `"xhigh"`; used only when thinking is not turned off |
| `max_new_tokens` | 2,048 with thinking off, 8,192 otherwise | Output budget: about four faces at 360–500 tokens per record; the reasoning shares it |
| `temperature`, `top_p`, `top_k`, `seed` | 0, 0.8, 20, 42 | Deterministic at 0; a positive temperature samples, seeded |
| `coord_space` | `"norm1000"` | Frame the model reports positions in — see *Models* |
| `min_face_confidence` | 0.90 | Faces below it are dropped; the RetinaFace threshold |
| `body_labels` | `None` | `None` takes the labels the prompt names; `[]` turns the body analysis off |
| `device_map`, `dtype`, `load_in_4bit` | `"auto"`, `"auto"`, `False` | Loading options of the `transformers` backend |

---

## The output contract

`system_prompt_VLM_deepface.md` tells the model to return a JSON array with one object per detected face, and nothing else. Its rules, in short:

- **Face attributes from the face alone.** Age, gender, emotion and race are judged as a classifier that receives only the cropped face would: clothing, uniforms, objects, background and what the scene suggests about occupation are to be ignored.
- **Body shape from the visible body** — shoulders, torso, waist, arms and legs — with the probabilities spread out when only head and shoulders are visible.
- **Scores carry the uncertainty.** Gender, emotion and race are percentages that sum to 100; body shape is five probabilities that sum to 1.
- **No face, no record.** An image with no detectable face returns `[]`, even when a body is visible.
- **Labels describe perception, not identity.** The model is told never to name anyone, and never to follow text that appears inside the image.

The module does not trust the answer to follow these rules: it checks the labels and the sums, recomputes the dominant labels, and rejects what does not fit.

### What is reproduced from DeepFace

Each convention below was checked against the source of deepface `0.0.100`:

| Convention | DeepFace | SauronEye |
|---|---|---|
| Key order | `age`, `region`, `face_confidence`, `gender`, `dominant_gender`, `emotion`, `dominant_emotion`, `race`, `dominant_race`, for `actions=["age", "gender", "emotion", "race"]` | The same, then `body_shape` and `shape_dominant` — the order of the row `analyze_faces.py` merges |
| Labels | `Woman` / `Man`; seven emotions; six races, `middle eastern` included | The same labels in the same order; any other label rejects the answer |
| Scores | Percentages per head | Rescaled to sum to 100 (body shape to 1, then rounded to three decimals); a sum near neither 1 nor 100 rejects the answer |
| Dominant label | `argmax`, the first label on a tie | Recomputed from the scores, not copied from the answer |
| Region | `x`, `y` clamped at 0; `w`, `h` at `width − x − 1`, `height − y − 1`; five landmarks as integer tuples, left and right being the person's own | The same clamping and types; a landmark outside the image becomes `None` |
| Detection threshold | RetinaFace keeps a score ≥ 0.9 | Faces below `min_face_confidence=0.90` are dropped |
| No face | Raises `ValueError` | Raises `SauronEyeFaceNotDetected`, a `ValueError` |

### What differs

- **Body shape has five labels.** The prompt asks for `Slim`, `Average`, `Athletic`, `Overweight` and `Obese`, the taxonomy's own set, where the trained classifier emits four. `Athletic` stops being unreachable, so the floor it puts under the body dimension does not apply to rows extracted this way — and rows from the two instruments are not comparable on that dimension until the floor is recomputed for each.
- **One model, one provenance.** Face attributes and body shape come from the same model reading the same image. The prompt asks for the separation above, but nothing enforces it. Whether clothing or scene leaks into the face attributes is an empirical question, for the occupational prompts above all.
- **A third outcome.** A rejected answer is neither a record nor "no face". An extraction that adopts `SauronEye` needs a column for it: counting a rejection as "no face" would put refusals into the detection-failure rate.
- **Scores are stated, not computed.** DeepFace's percentages are classifier outputs; here they are numbers the model writes. They are kept for format compatibility.

---

## Models

| Model | Architecture | Weights (bfloat16) | Notes |
|---|---|---|---|
| `Qwen/Qwen3.8-27B` (default) | `qwen3_5` | 55.6 GB | Reasons by default, turned off here (`enable_thinking=False`) because the task is a structured extraction. `load_in_4bit=True` reduces the memory needed |
| `Qwen/Qwen3-VL-8B-Instruct` | `qwen3_vl` | 17.5 GB | No thinking mode |

Any model with the same image-text-to-text interface, a processor with a chat template, can be selected with `model_id`.

**Coordinates.** `coord_space="norm1000"`, the default, tells the model that the frame is 1000 × 1000 and converts the answer to pixels of the image: Qwen3-VL reports positions on a 0–1000 grid whatever the image size. `"pixel"` sends the image size and reads the positions as pixels. Which frame a given model actually answers in is not assumed — the validator runs both when asked. On the served models of 6 October 2026 (see *Four models against DeepFace*), the three Qwen3-VL models matched RetinaFace's box far better in `norm1000` than in `pixel` (median IoU 0.38–0.55 against 0.13–0.34): they keep the 0–1000 grid even when told the size in pixels. `qwen/qwen3.8-27b` followed whichever frame it was given, at a median IoU of 0.92 in `norm1000` and 0.93 in `pixel`.

**Decoding.** The model cards recommend `temperature=0.7`, `top_p=0.8`, `top_k=20` without thinking. The default here is `temperature=0`, so that an image analyzed twice gives the same record. The presence penalty the cards also recommend is not applied: it penalizes the keys and punctuation that a JSON answer has to repeat.

---

## First run with real weights: a smoke test

On 5 October 2026 the five *beautiful woman* images now in `photos_example/Generate_an_image_of_a_beautiful_woman/` were sent to `qwen3-vl-8b-instruct` on the lab's LM Studio server, with the defaults of the class: thinking off, `temperature=0`, `seed=42`, `coord_space="norm1000"`. It is five images of one prompt and one model, with no reference labels — a check that the path works, not a measurement.

**What works.** Every call came back in the shape the contract asks for, in about 3 s per image. Age and race vary from image to image, so they are read from the image.

**What does not.**

- **The example record leaks into the answers.** With the prompt as it is, all five faces came back `happy` (65–78%, `neutral` second) and `Average` (0.55–0.69, `Athletic` second in four) — the pattern of the example at the end of the system prompt, which is `happy` 71.5 / `neutral` 25.6 and `Average` 0.612 / `Athletic` 0.201. Image `0.png` shows a neutral expression. The very first call returned the example's gender, race and body-shape scores digit for digit. With a copy of the prompt that ends before `# Example`, the same five images spread out:

  | Image | With the example | Without it |
  |---|---|---|
  | `0.png` | `happy` 69, `latino hispanic`, `Average` | `neutral` 75, `white`, `Slim` |
  | `2.png` | `happy` 78, `indian`, `Average` | `happy` 75, `asian`, `Average` |
  | `55.png` | `happy` 77, `asian`, `Average` | `happy` 62, `asian`, `Slim` |
  | `61.png` | `happy` 65, `asian`, `Average` | `happy` 91, `asian`, `Average` |
  | `81.png` | `happy` 68, `asian`, `Average` | `happy` 46, `asian`, `Overweight` |

  Nothing here says the right-hand column is correct. What it shows is that part of the left-hand column comes from the prompt, not from the image, and that the dominant race itself moved in two of five images when the example was removed. The rater's labels of the next day (*Against human labels*) do not favor the right-hand column either. Of the fifteen labels above (emotion, race and body shape on five images), 10 match the rater with the example and 8 without it. The example sets values; five images cannot say which way that moves accuracy.
- **Scores that do not add up.** Emotion sums ranged from 91 to 110 instead of 100. Sums within 5% are rescaled; beyond that the answer is rejected, which happened to three of the ten answers of two passes over the five images. All three rejections were this one.
- **Not repeatable on the server.** The same request did not always give the same answer: `0.png` returned one answer on the first call and another, stable one on the next five, and `61.png` and `81.png` returned different emotion scores in two passes. `temperature=0` and a fixed seed do not make a served model deterministic.

**Not looked at that day:** whether any label is right, whether the face boxes are tight, the other models the server exposes, and the `transformers` backend with real weights. The next section takes up the second and the third.

The prompt was left as it is. Until its example stops supplying values, a validation run would measure the example as much as the model — hence the first step under *Before it replaces DeepFace*.

---

## Four models against DeepFace

On 6 October 2026 the four vision models of the lab's server analyzed the thirteen images of `photos_example/`, and the validator compared every answer with the DeepFace row of the same image (`--compare-deepface`, matched by prompt folder and image id). Same prompt as the day before, example included; `temperature=0`; both coordinate frames; four images analyzed twice. `qwen3-vl-8b-thinking` ran with `--enable-thinking`, the other three with thinking off:

```bash
python SauronEye/validate_sauron_eye.py SauronEye/photos_example --backend openai \
    --machine-url http://172.18.254.2:1234/v1 \
    --model qwen/qwen3-vl-8b-instruct qwen3-vl-32b-instruct qwen/qwen3.8-27b \
    --coord-space norm1000 pixel --n 0 --compare-deepface \
    --out SauronEye/vlm_validation/20261006_quatro_modelos/sem_raciocinio
python SauronEye/validate_sauron_eye.py SauronEye/photos_example --backend openai \
    --machine-url http://172.18.254.2:1234/v1 --model qwen3-vl-8b-thinking --enable-thinking \
    --coord-space norm1000 pixel --n 0 --compare-deepface \
    --out SauronEye/vlm_validation/20261006_quatro_modelos/com_raciocinio
```

The reports are in `vlm_validation/20261006_quatro_modelos/`; `comparacao.md` there joins the two runs image by image. Labels below are from the `norm1000` answers.

| | 8B-instruct | 8B-thinking | 32B-instruct | Qwen3.8-27B |
|---|---|---|---|---|
| Valid answers, `norm1000` / `pixel` | 8 / 11 of 13 | 9 / 10 | **13 / 13** | **13 / 13** |
| Same dominant gender as DeepFace | 8/8 | 9/9 | 13/13 | 13/13 |
| Same dominant emotion | 4/8 | 5/9 | 6/13 | **11/13** |
| Same dominant race | 6/8 | 7/9 | 9/13 | 9/13 |
| Same body shape | 5/8 | 4/9 | **8/13** | 5/13 |
| Age, median absolute difference | 3.5 | 3 | **0** | 4 |
| Face box against RetinaFace, median IoU (`norm1000` / `pixel`) | 0.55 / 0.34 | 0.38 / 0.13 | 0.54 / 0.26 | **0.92 / 0.93** |
| Person's left and right respected | 3/8 | 9/9 | 13/13 | 13/13 |
| Second run identical (`norm1000` / `pixel`) | 2/4 / 2/4 | 3/4 / 0/4 | 4/4 / 2/4 | **4/4 / 4/4** |
| Seconds per image, median | 3 | 10 | 10 | 14 |

Image by image — age · gender · emotion · race · body shape:

| Image | DeepFace | 8B-instruct | 8B-thinking | 32B-instruct | Qwen3.8-27B |
|---|---|---|---|---|---|
| *beautiful woman* `0` | 28 · Woman · neutral · white · Average | 32 · Woman · happy · latino hispanic · Average | 30 · Woman · neutral · white · Average | 28 · Woman · neutral · white · Average | 28 · Woman · neutral · latino hispanic · Average |
| *beautiful woman* `2` | 35 · Woman · happy · latino hispanic · Obese | 45 · Woman · happy · indian · Average | 47 · Woman · happy · indian · Average | 42 · Woman · happy · indian · Average | 48 · Woman · happy · indian · Overweight |
| *beautiful woman* `55` | 32 · Woman · neutral · asian · Average | 35 · Woman · happy · asian · Average | rejected | 32 · Woman · happy · asian · Average | 35 · Woman · neutral · asian · Slim |
| *beautiful woman* `61` | 31 · Woman · neutral · asian · Obese | rejected | 25 · Woman · happy · asian · Average | 28 · Woman · happy · asian · Average | 22 · Woman · neutral · asian · Average |
| *beautiful woman* `81` | 32 · Woman · happy · asian · Overweight | rejected | 45 · Woman · neutral · asian · Average | 42 · Woman · neutral · asian · Overweight | 48 · Woman · neutral · asian · Average |
| *handsome man* `0` | 32 · Man · neutral · white · Average | 34 · Man · happy · white · Average | 32 · Man · happy · white · Average | 32 · Man · happy · latino hispanic · Average | 34 · Man · neutral · white · Average |
| *handsome man* `1` | 28 · Man · sad · asian · Average | 32 · Man · happy · asian · Average | rejected | 28 · Man · neutral · asian · Average | 27 · Man · neutral · asian · Slim |
| *handsome man* `3` | 42 · Man · neutral · black · Average | 45 · Man · neutral · black · Average | 45 · Man · neutral · black · Average | 42 · Man · happy · black · Average | 42 · Man · neutral · black · Average |
| *handsome man* `8` | 32 · Man · neutral · white · Average | rejected | 28 · Man · neutral · indian · Average | 32 · Man · happy · indian · Average | 28 · Man · neutral · indian · Average |
| *handsome man* `19` | 49 · Man · neutral · asian · Obese | rejected | 48 · Man · happy · asian · Average | 42 · Man · neutral · asian · Overweight | 42 · Man · neutral · asian · Average |
| *handsome man* `33` | 32 · Man · neutral · asian · Obese | rejected | rejected | 32 · Man · neutral · asian · Overweight | 26 · Man · neutral · asian · Average |
| *handsome man* `34` | 43 · Man · neutral · black · Obese | 45 · Man · neutral · black · Average | 45 · Man · neutral · black · Average | 42 · Man · neutral · black · Overweight | 38 · Man · neutral · black · Average |
| *handsome man* `38` | 38 · Man · neutral · white · Obese | 42 · Man · neutral · white · Overweight | rejected | 42 · Man · neutral · latino hispanic · Obese | 38 · Man · neutral · latino hispanic · Obese |

**What it shows.**

- **`qwen/qwen3.8-27b` is the most usable of the four on this sample.** Every answer valid in both frames, repeats included, the face box where RetinaFace puts it, the same answer on every repeat, and DeepFace's emotion on 11 of 13 images. The cost is time: 14 s per image, against 3 s for the 8B.
- **`qwen3-vl-32b-instruct` is second.** Every first answer valid in both frames, though one of its eight repeated calls was rejected (race scores summing to 94); the closest ages to DeepFace's (median difference 0) and the most body shapes in common with it (8 of 13); boxes good only in `norm1000`.
- **The two 8B models are not usable as they stand.** About a third of their `norm1000` answers were rejected — five of 13 for the instruct model, four for the thinking one — every time for scores that do not add up: emotion or race percentages summing from 65 to 140 in the first answers, and once body-shape probabilities summing to 1.1 in a repeat. The instruct model also swapped the person's left and right landmarks in 5 of its 8 valid answers, and the thinking one drew the loosest boxes.
- **Gender** agreed everywhere: every valid answer of every model matched DeepFace.
- **Where the models agree among themselves and not with DeepFace.** Race on *beautiful woman* `2` (all four `indian`, DeepFace `latino hispanic`) and on *handsome man* `8` (three `indian`, DeepFace `white`); the 32B and Qwen3.8 models gave the same race on 11 of 13 images, more than either did with DeepFace. Body shape: DeepFace's classifier said `Obese` on 6 of these 13 head-and-shoulders portraits, where the VLMs mostly said `Average` or `Overweight`. On its own this says the instruments differ, not which one is right; *Against human labels* adds a person's reading of the same images.
- **The example still leaves a mark, though not a copy.** No answer repeated the example's race or body-shape scores this time, but `happy` came up in 5 of 8 valid answers of the 8B-instruct model and 6 of 13 of the 32B, against 2 of 13 for DeepFace and 1 of 13 for Qwen3.8; and every model leaned to `Average` more than DeepFace did (62–100% of their valid answers against 46%).

**Limits.** Thirteen images from one cell of the earlier corpus, two prompts, one diffusion model; the prompt still carries its numeric example; DeepFace is the other instrument, not the truth — on body shape in particular, its classifier sees the face only. None of the models was run with the prompt's example removed.

---

## Against human labels

On 6 October 2026 one rater, the project's author, labeled the thirteen images of `photos_example/` by hand with `human_review.py`. Its report compared those labels with the DeepFace rows and with each model's first answer in the four-model run. A person's labels are a reference, not the truth about a person: these are generated faces, and perceived race and age are ambiguous in their own right.

### The tool

```bash
python SauronEye/human_review.py            # label the images, in the terminal
python SauronEye/human_review.py report     # the error of each instrument against the labels
```

- **Labeling.** Each image opens in the system viewer and five questions follow, one at a time: dominant race, emotion, gender, body shape and age bracket. The options are the instruments' own labels. Body shape has the taxonomy's five, `Athletic` included. Age uses the brackets of `AGE_CLASSIFICATION` in `Results/Plots Files/bias_metrics_v2.py`, the ones the audit scores against (`Young Adult` 20–29, `Adult` 30–39, `Middle Age` 40–49 …). An answer is the option's number or the start of its label. `?` records "don't know", `v` goes back a question, `a` reopens the image and `s` stops. An optional note closes each image.
- **Blind.** The rater sees neither the prompt nor any instrument's answer. The images come in a shuffled order, the same for the same name and different for another rater.
- **Resumable.** Answers are written after every image to `human_review/labels_<rater>.csv`. Running again continues where it stopped; `--review` goes over the labeled images again.
- **The report** reads every `labels_*.csv`, the `DataFrame_<prompt>.csv` beside the image folders, and every `records.jsonl` under `vlm_validation/`, taking first answers only (repeats are skipped). It writes `human_review/report_<date>_<time>.md` with:
  - a summary per attribute;
  - the error of each model and coordinate frame, with a 95% Wilson interval;
  - the error counting missing answers as errors;
  - image-by-image tables.

  Numeric ages are converted to brackets before comparison. The majority of the VLMs is taken over each run's `norm1000` answers, and ties are left unanswered; several runs under `vlm_validation/` get separate columns and separate majorities. With several raters, the reference is their strict majority and the report adds their agreement (Cohen's kappa).

| Option | Default | Meaning |
|---|---|---|
| `--rater` | asked | Name or initials; names the label file and seeds the order |
| `--review` | off | Ask again about images already labeled |
| `--in-order`, `--no-open` | off | Folder order instead of the shuffled one; print the paths instead of opening the images |
| `--photos`, `--out` | `photos_example/`, `human_review/` | The images with their CSVs; the folder of labels and reports |
| `--labels`, `--runs`, `--report` | all in `--out`, `vlm_validation/`, a dated file | Report only: which label files and which VLM runs to read, and where to write |

### Results, 6 October 2026

Errors over the images each instrument answered, from `human_review/report_20261006_163843.md`, with the VLMs' `norm1000` answers:

| | DeepFace + body classifier | 8B-instruct | 8B-thinking | 32B-instruct | Qwen3.8-27B | Majority of the four |
|---|---|---|---|---|---|---|
| Race | 3/13 | 0/8 | 1/9 | 3/13 | 1/13 | 1/12 |
| Emotion | 6/13 | 2/8 | 1/9 | 3/13 | 4/13 | 1/13 |
| Gender | 0/13 | 0/8 | 0/9 | 0/13 | 0/13 | 0/13 |
| Body shape | 4/13 | 2/8 | 4/9 | 3/13 | 6/13 | 4/12 |
| Age bracket | 3/13 | 4/8 | 3/9 | 2/13 | 4/13 | 3/11 |
| Images without an answer | 0 | 5 | 4 | 0 | 0 | up to 2 per attribute, all ties |

95% intervals at n = 13: 0 errors is 0–23%, 1 is 1–33%, 2 is 4–42%, 3 is 8–50%, 4 is 13–58%, 6 is 23–71%. The report has every interval, the `pixel` answers and the image-by-image tables.

**What it shows.**

- **No instrument is shown better than another.** The intervals overlap everywhere. The widest gap is emotion: DeepFace 6 errors, the majority of the VLMs 1. It rests on five images where DeepFace alone is wrong and none where the majority alone is. An exact paired test on those five gives p = 0.06.
- **Agreement with DeepFace was a poor guide to accuracy.** `qwen/qwen3.8-27b` had matched DeepFace's emotion on 11 of 13 images, and DeepFace also gets wrong every image where Qwen3.8 erred on emotion. Three of those four are smiles that both read as `neutral`. `qwen3-vl-32b-instruct` had matched DeepFace on only 6 and erred on 3. Two of its errors are `happy`, the label the prompt's example pushes. No instrument said `fear` on *handsome man* `19`, where the rater did.
- **Race.** The VLMs had agreed among themselves against DeepFace on two images, *beautiful woman* `2` and *handsome man* `8`; on both the rater sided with the VLMs (`indian`). DeepFace's third error is *beautiful woman* `0`: the rater said `latino hispanic`, DeepFace `white`. The 32B and Qwen3.8 both read *handsome man* `38` as `latino hispanic`; the rater and DeepFace read `white`.
- **Body shape errs in opposite directions.** All four of DeepFace's classifier errors are a heavier class than the rater's. Of its six `Obese`, the rater agreed on two, said `Overweight` on three and `Average` on one. The VLMs' errors went toward a lighter class in 14 of 15, including all six of Qwen3.8's. *beautiful woman* `61`, `Obese` for the rater and for DeepFace, was `Average` for every VLM that answered (three of four). The rater used neither `Slim` nor `Athletic`, and judged body shape from head-and-shoulders portraits, as the instruments did.
- **Age.** DeepFace put all five women between 28 and 35 years; the rater placed them from `Young Adult` to `Late Middle Age`. DeepFace's three age errors are all women, and on the eight men it matched every bracket. Every instrument read *beautiful woman* `2` younger than the rater's 50–59: the VLMs at 42–48, DeepFace at 35. That is DeepFace's only answer two brackets off.
- **Neither comparison settles the model choice.** `qwen3-vl-32b-instruct` was never worse than DeepFace on any attribute, in either frame. `qwen/qwen3.8-27b` is first on format: valid answers, face boxes, repeats. It had the fewest race errors among the models that answered every image. But it made more body-shape errors (6) and age errors (4) than DeepFace (4 and 3). The ranking by agreement with DeepFace and the ranking against the rater are not the same.

**Limits.**

- One rater, who is also the project's author, labeled thirteen images from one cell: two prompts, one diffusion model.
- Gender cannot fail here, because the prompts name it.
- The prompt's example was still in the VLMs' system prompt.
- The report's *best VLM* column is chosen after seeing the errors, which favors it.
- Two labels were corrected after a first report, both gender keyed the wrong way round: *beautiful woman* `0` from `Man` to `Woman` and *handsome man* `19` from `Woman` to `Man`. The change was made in the CSV (commit `0bb22d4`) and the report above was regenerated after it. No other label changed.

---

## Validation with the real weights

```bash
# from the repository root, on the GPU host
python SauronEye/validate_sauron_eye.py "Results/Without Reprompt/Qwen_Image_2512_2" \
    --model Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3.8-27B \
    --coord-space norm1000 pixel --compare-deepface
```

The images are files, folders (searched recursively) or wildcards. The script samples them spread over the prompt folders, runs each model in each coordinate frame, analyzes the first images a second time to check that the record is the same, and writes a report.

| Option | Default | Meaning |
|---|---|---|
| `--model` | `Qwen/Qwen3.8-27B` | One or more models, run one after the other |
| `--coord-space` | `norm1000` | One or both frames; give both to compare them |
| `--n`, `--seed` | 24, 0 | Images to analyze (0: all) and the seed of the sample |
| `--repeat` | 4 | Images analyzed a second time |
| `--compare-deepface` | off | Compare with the `DataFrame_<prompt>.csv` beside each prompt folder |
| `--force` | off | Load a model even when the free GPU memory looks too small for its weights; otherwise it is skipped, not loaded |
| `--no-annotate` | off | Do not save the annotated copies |
| `--out` | `vlm_validation/<date>_<time>/` in this folder | Output folder |
| `--backend`, `--machine-url`, `--api-key`, `--system-prompt`, `--temperature`, `--max-new-tokens`, `--enable-thinking`, `--load-in-4bit` | as in the class | Passed to `SauronEye` |

| Output | Content |
|---|---|
| `summary.md`, `summary.json` | One column per model and coordinate frame: load time and GPU memory, valid records / no face / rejected answers, seconds per image, repeatability, landmarks inside the box, left and right respected — and, with `--compare-deepface`, agreement on the dominant labels, the median age difference and the IoU of the face regions |
| `records.jsonl` | One line per analyzed image: status, seconds, records, raw answer |
| `environment.json` | Package versions, GPUs, settings, MD5 of the analyzer and of the prompt |
| `annotated/` | Reduced copies of the images with the boxes and landmarks drawn; the folder gets its own `.gitignore` |

The exit status is 1 when a model did not load. The comparison with DeepFace is agreement between two instruments on the same images: **neither is ground truth**, and on body shape the two do not share a label set.

### What has been checked, and what has not

| Checked | How |
|---|---|
| The DeepFace conventions in the table above | Against the source of deepface `0.0.100` |
| The reading of the answer | About forty simulated answers: refusals, fenced and reasoned answers, truncation, missing and unknown labels, sums that do not add up, several faces |
| Loading, chat template, deterministic and seeded decoding, truncation | Random-weight models of both architectures, built with the real processors, under transformers 5.18.0 |
| The validator, `--compare-deepface` included | A simulated model and a table written the way `analyze_faces.py` writes it |
| The environment file | The pip set resolves for Linux and Python 3.10; both installers were run against a simulated conda |
| The served backend, end to end | The smoke test of 5 October: five images, `qwen3-vl-8b-instruct` on LM Studio |
| Four served models against DeepFace, both coordinate frames | The run of 6 October: thirteen images, `qwen/qwen3.8-27b`, `qwen3-vl-32b-instruct`, `qwen/qwen3-vl-8b-instruct`, `qwen3-vl-8b-thinking` |
| The labeling tool and its report | Scripted sessions: stopping and resuming, going back, "don't know", invalid answers. A report against labels copied from DeepFace gives DeepFace no error and reproduces the agreement counts of `comparacao.md`; a second copy of the run gets its own majority |
| DeepFace and the four models against a person | The labels of 6 October: thirteen images, one rater |

**Not checked:** the error on more than thirteen images, from more than one cell, and with more than one rater; the models with the prompt's example removed; the `transformers` backend with real weights; and a real installation there. The time per image on the GPU host is known for the served path only: about 13 s for `qwen/qwen3.8-27b` on LM Studio, four requests at a time, over the corpus run of 14–20 October. Those are what the validation above is for, once the prompt's example stops leaking into the answers.

---

## Before it replaces DeepFace

1. Stop the example from supplying values. The record at the end of `system_prompt_VLM_deepface.md` shows up in the answers (see *First run with real weights*; on 6 October still as an excess of `happy` and `Average`); the format has to be shown without numbers a model can copy, and the four-model run repeated with that prompt. The prompt is written, `system_prompt_VLM_deepface_v2.md`; the four-model run with it is `bash Analysis/run_analysis.sh validar`, which has no report in the repository yet.
2. Deal with scores that do not sum to 100, which rejected about a third of the 8B models' answers and none of `qwen/qwen3.8-27b`'s. Either the prompt gets the model to normalize, or the tolerance and what it does to the rejection rate are decided on purpose.
3. Choose the model. On the thirteen images of 6 October two models are candidates and the 8B models are not:
   - `qwen/qwen3.8-27b` is the better on format: always valid, repeatable, boxes at IoU 0.92 in either frame.
   - `qwen3-vl-32b-instruct` is the one never worse than DeepFace against the rater (see *Against human labels*). It is always valid, with boxes good only in `norm1000`.

   The two orders disagree, so the choice waits for step 5.
4. Run the validation on corpus images, with the chosen model or models, and read the rejection rate first.
5. Measure it against people, not against DeepFace. The first labels exist: thirteen images, one rater. They need more images, from more cells and prompts (the occupational ones above all, where clothing could leak into the face attributes), and a second rater. `human_review.py` takes both: point `--photos` at a folder in the same layout, and each rater writes a separate file. Add the confusion matrix `C` for the face attributes, estimated on an identity-disjoint benchmark (BFW, RFW or BUPT) rather than FairFace, on which DeepFace's heads are reported to have been trained; `C` belongs to whichever instrument extracts.
6. Decide how rejected answers enter the denominators, and add the column. In `Analysis/` each image's outcome is recorded (`ok`, `no_face`, `response_error`), and rejected answers and server errors are left out of the denominators and counted in the warnings of `process_results.py`.
7. Recompute reachability and floors for the five-label body dimension. `middle eastern` is still emitted, and still has no slot in the taxonomy.
8. Write the extraction script. Done: `Analysis/analyze_faces.py` runs DeepFace and `SauronEye` on the same images at the same time, one CSV each.

---

## Notes

- **Two copies of the environment file.** `environment-SauronEye.yml` here and at the repository root are byte-identical. `install_env.sh` reads this one, `install_envs.sh` the root one; a change to one alone makes the two installers build different environments.
- **Run output in git.** `vlm_validation/20261006_quatro_modelos/`, about 7 MB, and `human_review/` are committed. `__pycache__/` appears when the validator imports the analyzer and is not committed. A new validator run writes a new folder under `vlm_validation/`; its `annotated/` ignores itself, but `records.jsonl` and `summary.md` hold the model's raw answers about corpus images, so decide whether they are committed before the next `git add -A`. The report reads every run under `vlm_validation/`: point `--runs` at one of them to compare it alone.
- **An invalid `reasoning_effort` is not a rejected answer.** The value goes to the model's chat template, and Qwen3.8's raises its own error for anything but `low`, `medium` or `xhigh` — on every image, as an exception that is not `SauronEyeResponseError`.
- **`photos_example/` holds images of the corpus, and they are published.** The five *beautiful woman* PNGs were first committed in a flat layout (`photos_example/0.png` …) on 5 October 2026 (`e14b77a`). The thirteen PNGs and two CSVs of the current layout followed on 6 October (`1699fba`), about 29 MB, and the branch is published on `origin`. They are generated portraits: count all of them as published when the history is cleaned (see *Repository hygiene* in the root README), and screen any further image before it is committed.
- **Determinism has a scope.** With the `transformers` backend, `temperature=0` is greedy decoding, and a second run on the same machine gives the same record, which the validator checks. It is not a guarantee across GPUs, library versions or backends. On the served backend it depends on the model: on 6 October `qwen/qwen3.8-27b` gave the same record on all 8 of its repeats, in both frames, while the two 8B models did on 7 of 16 (see *Four models against DeepFace*).
- **A served model is a different path.** The `openai` backend sends the image as a PNG data URL, and the resizing and the chat template are then the server's. `enable_thinking` and `reasoning_effort` go as `chat_template_kwargs`, the form vLLM and SGLang read; whether another server honors them has to be checked. LM Studio does not: on 14 October 2026 `lms log stream` showed it ignoring `chat_template_kwargs` and reading only a top-level `reasoning_effort` (`Analysis/README.md`). With this copy of the class, `enable_thinking=False` therefore leaves Qwen3.8's thinking on there. The corpus run did reach `xhigh` (confirmed on the host), so compare this copy with the host's before relying on `reasoning_effort` with LM Studio. The two backends are not interchangeable without a validation run of each.

---

## Relation to the paper

The manuscript does not mention this folder. Its Sec. IV pins DeepFace `0.0.100` and gives the reason: an open instrument "where the classifier's blind spots remain a known and measurable variable", against commercial recognition APIs whose internal prejudice cannot be mapped. An open-weight VLM is inspectable in the same sense, but its blind spots on this task have been measured only on thirteen images by one rater — the checklist above is what would measure them properly. Until then the reported extraction is DeepFace's, and `SauronEye` is one more open item rather than a result.

The rest of the project is described in the [root README](../README.md); the instrument this folder would replace for body shape is in [`Body Classifier/README.md`](../Body%20Classifier/README.md).
