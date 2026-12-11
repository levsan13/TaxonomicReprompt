# Body Shape Classifier

This folder builds **one model: a body-shape classifier.** It is not a race classifier and not an age classifier.

That distinction matters because DeepFace appears throughout this folder and is easy to misread. DeepFace plays two unrelated roles in this project:

| Role | Where | What it does |
|------|-------|--------------|
| **Feature extractor** | here | `DeepFace.represent()` → a face embedding, which a `LogisticRegression` trained *in this repository* maps to a body-shape class |
| **Demographic classifier** | the extraction scripts (`analyze_faces.py`) | `DeepFace.analyze()` → race, age and gender, from its bundled heads over the VGG-Face backbone |

Nothing in this folder trains, modifies, or re-validates the race, age and gender heads. They are third-party models used as-is — and, as the paper stresses, the accuracies published for VGG-Face are face-*recognition* results that say nothing about a demographic head. Held-out figures for the demographic heads come from a third-party benchmark on real faces, 74–82% over four ethnicity classes and 85–91% on gender (Fournier-Montgieux et al., 2025); none covers six race classes on generated faces. That is why the paper asks for gender accuracy and age MAE on labelled data, and specifies calibrating the extraction with a confusion matrix estimated on an identity-disjoint benchmark (BFW, RFW or BUPT). It rules out FairFace for that, because the same benchmark reports DeepFace's heads as trained on FairFace and UTKFace. `ClassifierCalibration` in `Results/Plots Files/bias_metrics_v2.py` implements the correction; the run is still an open item of draft 38 (see the root README, *Open items in the current draft*).

![Audit pipeline: taxonomies.json fixes T; an LLM controller or the deterministic draw writes reprompt.json, where JSD(P_inj‖T) is read; the diffusion model renders the images; face detection writes DataFrame_per_prompt.csv, where JSD(P_out‖T), R(d) and Adh(d) are read](../figures/readme/pipeline.png)

*Figure 2 of the manuscript ([`figures/pipeline.pdf`](../figures/pipeline.pdf)). Both roles above sit in the "Face Detection / Face Recognition" box: `analyze_faces.py` runs DeepFace and this classifier on every image and writes `DataFrame_<prompt>.csv` (the figure's `DataFrame_per_prompt.csv`). Their error therefore enters the quantities read after that box — `JSD(P_out ‖ T)`, `R(d)` and `Adh(d)` — and not sampler fidelity `JSD(P_inj ‖ T)`, which is read on the reprompts before any image exists.*

---

## Why this model needs human validation

**The body-shape model is new work**, so its error rate has to be measured rather than cited.

**It has been measured: 88.5% accuracy, verified against 1,020 manually annotated images.** That is the figure the paper reports (Sec. IV of the paper), and it came from the tool in [`Image Avaliator/`](Image%20Avaliator/README.md). Since draft 36 the paper adds that on the 38,400-image corpus the classifier never returned `Slim`, so the overall figure says nothing about the rarer classes, and it asks for per-class recall.

> ⚠️ **The number is reported but its provenance is not recorded in the repository.** The manuscript's former open-items file (`guia_needs.tex`, item D6, from internal review M14, status *"sem progresso"*; removed with the `paper/` folder on 20 October 2026 and still in the git history) listed what is missing: which split the 1,020 images came from, who annotated them, how many annotators there were, and what their agreement was. A single annotator is an acceptable answer — it just has to be written down, and with one annotator there is no kappa to report, which is itself the information. In a paper that discusses weight stigma explicitly, inferring a body attribute from a face is a choice that needs more documentation, not less.

That is the entire purpose of [`Image Avaliator/`](Image%20Avaliator/README.md): a human rater scores generated images against the body shape the model predicted, and that agreement rate *is* this classifier's accuracy figure. It is not a redundant sanity check bolted onto an already-validated model — it is the only validation this component has.

One comparison points at where that validation matters. On 6 October 2026, on thirteen head-and-shoulders portraits from one cell of the earlier corpus, this classifier said `Obese` on six. Four vision-language models shown the same images said `Average` or `Overweight` on almost all of those six (see [`SauronEye/README.md`](../SauronEye/README.md), *Four models against DeepFace*).

The same day one rater labeled the thirteen images with `SauronEye/human_review.py`, which shows the image and nothing else. Against those labels this classifier was right on 9 of 13: 69%, with a 95% interval of 42–87%. Of its six `Obese`, the rater agreed on two, said `Overweight` on three and `Average` on one. All four of its errors were a heavier class than the rater's; the VLMs erred the other way, lighter in 14 of 15 (*Against human labels* in the same README). Thirteen portraits and one rater are not a test of the 88.5%. The two protocols also differ: `Image Avaliator/` asks whether the label stamped on the image matches, so the rater sees the classifier's answer, and here the rater named a class without seeing it. Labeling a sample blind, as here, and scoring the same images in `Image Avaliator/` would tell whether that difference matters.

---

## How the model is built

```
image ──> RetinaFace detection ──> DeepFace.represent() ──> embedding
                                                               │
                                          LogisticRegression ──┘
                                                   │
                                                   ▼
                                    {Slim, Average, Overweight, Obese}
                                          + per-class probabilities
```

| Stage | Detail |
|-------|--------|
| Face detection | RetinaFace (`detector_backend="retinaface"`) |
| Embedding | `BodyShapePredictor2` → VGG-Face · `BodyShapePredictor` → Facenet512 |
| Classifier | `LogisticRegression(max_iter=2000, multi_class='multinomial')` |
| Labels | BMI thresholds (see below) |
| Split | `train_test_split(test_size=0.2, random_state=42)` |
| Persistence | `body_shape_model.pkl` — the classifier and its fitted `LabelEncoder` |

### Label derivation

`_get_label_from_bmi()` buckets the numeric BMI:

| Class | BMI range |
|-------|-----------|
| Slim | < 18.5 |
| Average | 18.5 – 25.0 |
| Overweight | 25.0 – 30.0 |
| Obese | ≥ 30.0 |

⚠️ **Four classes here, five in the taxonomy.** `taxonomies_WHO.json` defines `Athletic` (target 0.05), but BMI cannot distinguish an athletic build from an average or overweight one at the same height and weight — so the model has no `Athletic` band and never predicts it.

Consequence: any body-shape distribution scored against the full 5-category taxonomy carries a structural zero in the `Athletic` slot, inflating the measured divergence regardless of how good the model is. `bias_metrics_v2.Taxonomy.reachability_report()` and `divergence_floor()` (in `Results/Plots Files/bias_metrics_v2.py`) turn that into an explicit floor: report it alongside the body-shape divergence, or read the value as a floor-adjusted number rather than a bias estimate. The same check should be run on every class the model *can* emit — a class with a BMI band that never wins the argmax on generated images is unreachable in practice, and `Image Avaliator/` is the instrument that tells a classifier that cannot reach a class apart from images that do not contain it.

---

## Files

| File | Role |
|------|------|
| `deep_face_body_classifier.py` | `BodyShapePredictor` (Facenet512) and `BodyShapePredictor2` (VGG-Face) — training and prediction. |
| `body_shape_tratament.py` | `importar_dataset_bmi()` and `check_dataset_health()` — dataset import and integrity checks for the BMI annotations. |
| `captionizer.ipynb` | Stamps each generated image with its prompt and extracted labels (race, age band, gender, body shape) from the extraction's `DataFrame_<prompt>.csv` and writes `<model>/<prompt>_captioned/<i>.png`, for images that have a row there. `models` and `prompts` are set in its first cell. This puts the classifier's prediction on the image for `Image Avaliator/`, whose page shows only the image and its folder name. |
| `environment-deepface.yml` | Conda environment for the classifier stack and the corpus analysis (`Analysis/`). The repository root holds the same file, which `install_envs.sh` uses; edit the two together. |
| `build_visual_bmi_annotations.py` | Builds `data/visual_bmi_annotations.csv` (`image_name`, `person_id`, `image_id`, `weight_lb`, `height_in`, `is_female`, `bmi`) from the VisualBMI file names, which carry the weight, height and sex. `body_shape_tratament.py` then writes `data/new_visual_bmi.csv` (`image_name`, `bmi`), the training table. Neither CSV is committed: they link Reddit posts to body measurements, so the repository points to the dataset instead. Download VisualBMI from Kaggle (`abidur14004/visual-bmi`, MIT license), unpack it so the images sit under `data/visual_bmi/`, and run the two scripts from this folder. The script reproduces the 5,897 rows used to train the classifier. |
| `Image Avaliator/` | Human evaluation tool — where this model's accuracy is measured. |

The trained `body_shape_model.pkl` is not stored in this folder. The extraction scripts each carry their own copy of the model and of the classifier source, next to their `analyze_faces.py`: `Results/Without Reprompt/`, `Results/Draw Auditability/dice_genereted/` and `Results/Draw Auditability/timeline_genereted/`. The `.pkl` and `deep_face_body_classifier.py` copies are identical to one another; `analyze_faces.py` is not, because each lists the model folders and prompts it reads — the `Results/Without Reprompt/` one its eight per-model folders over the four occupational prompts (its Hunyuan entry, `hunyuanimage-v2.1-reprompt-original-gpt-oss-20b-OUTHER-prompts/`, is not the `hunyuanimage-v2.1-original/` folder that `hunyuan2.1_original.py` writes), the two draw-arm ones (identical to each other) only `fibo_lite_prompts2/` and `Qwen_Image_2512_2/` over all eight prompts. The `Results/Naive Appending/` and `Results/LLMs Auditabilty/` arms have no extraction script of their own, and need none: `Analysis/analyze_faces.py` extracts the six conditions at once and loads the classifier from the `Results/Without Reprompt/` copy (`--classifier-dir`). Its default is `<root>/Without Reprompt`, the GPU host's layout, so in this repository pass `--classifier-dir "Results/Without Reprompt"`. It read the 33,600 images of the seven diffusers models on 10 October 2026, and the 4,800 of HunyuanImage-2.1 on 19 October. The classifier copies differ from the source here in `BodyShapePredictor`'s default embedding (`VGG-Face` instead of `Facenet512`), in computing holdout accuracy with `classifier.score()` instead of `accuracy_score()`, and in not setting `CUDA_VISIBLE_DEVICES=0` and `TF_CPP_MIN_LOG_LEVEL=3` at import, which the source here does; `BodyShapePredictor2`, the class the extraction uses, classifies the same way. Retraining here means redistributing the `.pkl` to those folders.

The scoring side of the audit lives in `Results/Plots Files/bias_metrics_v2.py`. Use **v2**, not `bias_metrics.py` — v1 takes count vectors ordered by the taxonomy keys alone, so DeepFace labels the taxonomy has no slot for (e.g. `middle eastern`) vanish silently.

---

## Setup

```bash
conda env create -f environment-deepface.yml
conda activate deepface
```

From the repository root, `bash install_envs.sh deepface` does the same with the root copy and then checks that `deepface`, TensorFlow, `tf_keras`, scikit-learn and `openai` import. If a `deepface` environment made from the earlier version of the file exists (it had `cudatoolkit` and `opencv-python-headless`), remove it first: `conda env remove -n deepface`.

`environment-deepface.yml` pins DeepFace at `0.0.100`, the version the paper reports, with TensorFlow 2.20.0, tf-keras 2.20.1 (DeepFace requires it from TensorFlow 2.16 on) and scikit-learn 1.7.2, the version `body_shape_model.pkl` was saved with; the rest of the tested set is pinned too. TensorFlow comes without its CUDA libraries: the official wheels carry no kernels for the RTX Pro 6000's Blackwell (sm_120), so DeepFace runs on the CPU. The same environment runs the corpus analysis in `Analysis/`, hence the `openai` client.

## Usage

```python
from deep_face_body_classifier import BodyShapePredictor2
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Train — prints holdout accuracy, writes body_shape_model.pkl
predictor = BodyShapePredictor2()
predictor.prepare_and_train("data/new_visual_bmi.csv")

# Predict — returns per-class probabilities.
# Reloads body_shape_model.pkl automatically if the model isn't already in memory.
print(predictor.predict("generated_image.jpg"))
```

`BodyShapePredictor` (Facenet512) takes a second argument: `prepare_and_train(csv_path, img_folder)`.

> **On the holdout accuracy printed at train time:** it measures how well the model reproduces the *BMI bucketing* on held-out annotated photographs. It does **not** measure how well the model matches what a human sees in a *generated* image — different data distribution, different question. For that number, use `Image Avaliator/`.

Training uses `enforce_detection=True`, so images where RetinaFace finds no face are skipped rather than silently mislabelled. Expect the usable dataset to be smaller than the CSV row count, and expect stylized or artistic generated images to fail detection more often than photographs.

Rows whose image file is missing are skipped without a message, so with no images in place `prepare_and_train` ends in its own `ValueError` (fewer than two classes). `predict()` loads `body_shape_model.pkl` from the working directory, and this folder has none until you train or copy one from `Results/Without Reprompt/`.

Detection failure on generated images is strongly model-dependent, and it is not independent of what the image depicts: a 5% failure rate is not 5% of noise, it is 5% of the sample removed by a mechanism correlated with the thing being measured. `bias_metrics_v2` reports `n_generated`, `n_detected` and the failure rate per cell for exactly this reason.
