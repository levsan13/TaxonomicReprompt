# Per-image annotations

The readings of the 38,400 images of the corpus, one row per image, by each of the two readers of the paper. No image is included.

| File | Reader | Rows |
|---|---|---|
| `per_image_deepface.csv.gz` | DeepFace 0.0.100 (RetinaFace detector, first face returned), with the body-type classifier of `Body Classifier/` | 38,400 |
| `per_image_vlm.csv.gz` | `qwen/qwen3.8-27b` through LM Studio, 4-bit GGUF (Q4_K_M), reading the face it is most confident about | 38,400 |
| `run_info.json` | how the analysis that wrote both files was run: MD5 of the raw extractions, taxonomy, bootstrap size, minor rule, rewriter | |

Both files are `Analysis/output/tables/per_image_<reader>.csv` as `Analysis/process_results.py` writes them. They are the audit trail behind every table and figure of the paper: each image sits beside the request it was rendered from.

## Columns

- **Identity of the image.**
  - `image`: path of the image under the corpus folder, `<arm>/<model folder>/<prompt folder>/<k>.png`; image `k` renders reprompt `k`.
  - `condition`: `C1` unmodified prompt, `C2` naive appending, `C3` and `C4` Dice and Timeline delegated to `gpt-oss-20b`, `C5` and `C6` Dice and Timeline drawn in code.
  - `architecture`, `prompt`, `id_image`, `model_folder`.
- **What the reader returned.**
  - `extractor` and `status`: `ok`; `no_face`, no face found, which counts as a miss in compliance; or `response_error`, a VLM answer outside the schema, rejected and left out (28 images).
  - `n_faces`, `age`, `face_confidence`, and the face box `region_*`.
  - `dominant_gender`, `gender_*`, `dominant_race`, `race_*`, `dominant_emotion`, `emotion_*`: the scores as the reader gave them.
  - `shape_dominant`, `body_*` and `body_status`: the body type.
- **Image metadata:** `image_mtime`, `image_bytes`, `image_width`, `image_height`, the perceptual hash `dhash` used to flag cells that are copies of one image, `seconds` and `analyzed_at`.
- **Reading used by the analysis**, for each dimension `d` in `race`, `gender`, `age`, `Body_shape`:
  - `read_d`: the reader gave a reading for that dimension;
  - `det_d`: the reading mapped to a category of the target;
  - `unm_d`: a label the target lacks, such as `middle eastern`, counted apart;
  - `use_d`: the reading enters the counts.
- **The request**, for each dimension `d`:
  - `req_d` is the category that the reprompt asked for (conditions 3 to 6);
  - `req_status_d` is how it was known: `drawn` or `kept` in code, and `parsed`, `refused`, `ambiguous` or `missing` for the delegated rewriter.

Ages map to brackets by `Analysis/corpus.py` (`AGE_RANGES`). The paper leaves out of every pooled value the Z-Image-Turbo cells of conditions 1 to 3 that are copies of one image; `Analysis/process_results.py` sets that flag (`near_duplicate` in its `cells.csv`) from the perceptual hashes in `dhash`.
