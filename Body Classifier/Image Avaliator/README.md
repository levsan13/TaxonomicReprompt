# 📸 Interactive Image Evaluator

A system to evaluate multiple images organized in different folders, with automatic statistics calculation.

## 🎯 What this measures

This tool exists to **measure the accuracy of the body-shape classifier** trained in `Body Classifier/`.

That classifier is new work built in this repository — DeepFace embeddings fed into a LogisticRegression — so it has **no published accuracy to cite**. A human rater supplies it: the agreement rate you produce with this tool *is* that model's accuracy figure.

**A run has already been done: 88.5% over 1,020 images**, and that is the number the paper reports. `result.pdf` in this folder is a browser print of that run's results (1,020 images, 903 Matches, 117 Does Not Match). The page has no save or export: ratings live in page memory and are lost on reload or restart, so print the results screen before closing it.

> ⚠️ **Record the metadata for the next run — the last one's is not in the repository.** The manuscript's former open-items file (`guia_needs.tex`, item D6; removed with the `paper/` folder on 20 October 2026 and still in the git history) flagged the 88.5% as reported-but-not-verifiable, and draft 38 still asks for the classifier's per-class recall: the evaluation split, the identity and number of annotators, and the inter-annotator agreement are not written down. Before scoring another batch, decide and record: which images, chosen how, rated by whom. If one person rates alone, say so — it is acceptable and there is simply no kappa to report, which is itself worth stating.

That makes this a measurement instrument, not a spot check. Score every image in the batch, not a convenience sample, or the resulting number does not mean what it claims to.

## ✨ Features

- ✅ Evaluates images from **multiple folders**
- ✅ **Simple and clean** interface (just image and buttons)
- ✅ Previous/Next **navigation**
- ✅ Progress **visual indicators**
- ✅ **Automatic statistics** at the end
- ✅ **Offline** compatibility (no internet needed)

## 📁 Folder Structure

```
├── evaluator.html          ← Open this file in the browser
├── generate_config.py      ← Script to generate the configuration file
├── config.json             ← Auto-generated (do not edit manually)
├── result.pdf              ← Browser print of the reported run's results (1020 images, 903 Matches)
├── folder1/
│   ├── image1.png
│   ├── image2.jpg
├── folder2/
│   ├── photo1.png
```

## 🚀 How to Use

### 1️⃣ Prepare the Images
Organize your images in subfolders. Do not place images in the root directory — they will be ignored.

⚠️ The scan is **one level deep only**. Images in `folder1/subfolder/` are not picked up; flatten them into `folder1/`. The folders `.git`, `__pycache__`, and `.venv` are skipped.

Generated images are not stored in the repository. The generation scripts write them to `<model>/<prompt>/` (`Results/Without Reprompt/` and `Results/Naive Appending/`) or `<method>_genereted/<model>/<prompt>/` (`Results/LLMs Auditabilty/` and `Results/Draw Auditability/`), which is deeper than the tool scans. The page shows only the image and its folder name (`config.json` carries no prediction), so the predicted body shape has to reach the rater through one of the two. Run `Body Classifier/captionizer.ipynb` (set `models` and `prompts` in its first cell) after the extraction has written `DataFrame_<prompt>.csv`: it stamps each image with its extracted labels, body shape included, into `<model>/<prompt>_captioned/`. Copy or link those `_captioned/` folders into this folder. Alternatively, sort the images into one subfolder per predicted class, using the `shape_dominant` column of that `DataFrame_<prompt>.csv`.

### 2️⃣ Generate the Configuration File
In your terminal/command prompt, run:
```bash
python3 generate_config.py
```

### 3️⃣ Start Evaluating

`evaluator.html` loads `config.json` with `fetch()`, which browsers refuse for a page opened straight from disk (`file://`), so serve this folder locally:
```bash
python3 -m http.server 8000
```
Then open `http://localhost:8000/evaluator.html` in any web browser and start classifying the images.

### 4️⃣ Read the Results

Each image is scored **✓ Matches** or **✗ Does Not Match** — does the body shape the classifier predicted actually match what the image shows? The results screen opens when the last image in the list is scored, whether or not every earlier one was. Unscored images count in Total Images but in neither Matches nor Does Not Match, so check the indicator dots before scoring the last image. The page rounds both percentages to whole numbers, so take the accuracy figure for the body-shape model as Matches ÷ Total Images from the counts.

The four body-shape classes come from BMI thresholds in the training data: **Slim** (BMI < 18.5), **Average** (18.5–25), **Overweight** (25–30), **Obese** (≥ 30). `Athletic` exists in `taxonomies_WHO.json` but **not** in the classifier — BMI cannot separate an athletic build from an average or overweight one, so the model never predicts it. Do not score images against a class the model cannot output.

### Choosing the batch

An aggregate agreement rate can be high while the model is unable to reach one of its classes, if the sample is dominated by the classes it does reach. When the question is whether the classifier can reach a given class — `Slim` in particular — score images chosen for it rather than a uniform random sample: if the rater marks Does Not Match on visibly underweight images the model called `Average`, the classifier cannot reach the class; if the rater agrees throughout, the images do not contain it. Either answer is worth recording.

## 🔗 Where This Fits

Each demographic dimension in the audit gets its accuracy from a different place:

| Dimension | Source | How its accuracy is established |
|-----------|--------|---------------------------------|
| Race | DeepFace head over VGG-Face, off the shelf | A third-party benchmark on real faces gives 74–82% over four ethnicity classes (Fournier-Montgieux et al., 2025), none on six classes or generated faces; the paper specifies calibration with a confusion matrix estimated on an identity-disjoint benchmark (BFW, RFW or BUPT, not FairFace), not yet estimated |
| Age | DeepFace head over VGG-Face, off the shelf | To be measured as mean absolute error on labelled data, and calibrated the same way |
| Gender | DeepFace head over VGG-Face, off the shelf | 85–91% on real faces in the same benchmark; to be measured as accuracy on labelled data, and calibrated the same way |
| **Body shape** | **Trained here** (`deep_face_body_classifier.py`) | **This tool — human rating** |

The published VGG-Face accuracies are face-*recognition* results and license no claim about a demographic head, which is why the off-the-shelf rows are to be calibrated rather than taken as given.

DeepFace plays two unrelated roles in this project and they are easy to confuse. For race, age and gender it is the *classifier*. For body shape it is only a *feature extractor* — `DeepFace.represent()` produces an embedding, and the classification on top of it is trained in this repository from BMI-labelled data.

So this evaluator is not a general-purpose "is the image right" check, and it is not a tiebreaker between the vision and LLM audits. It is the validation step for one specific model.

## ❓ Troubleshooting

**`config.json` file not found**

- Run `python3 generate_config.py` in the root folder (Windows: `python generate_config.py`).
- On success you should see: `✅ config.json file generated successfully!`

**No images found**

- Make sure images are inside subfolders — images in the root directory are ignored.
- Supported formats: `PNG`, `JPG`, `JPEG`, `GIF`, `WEBP`, `BMP`.

**Images do not load in the browser**

- Open the page through the local server of step 3, not from disk — a `file://` page cannot fetch `config.json` and shows a fetch error instead of images.
- `config.json` must sit next to `evaluator.html`, and both next to the image subfolders.
- Re-run `generate_config.py` after adding or renaming any images — the config is a static snapshot, not a live scan.
