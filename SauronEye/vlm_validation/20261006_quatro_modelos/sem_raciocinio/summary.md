# VLM analyzer validation

- Date: 2026-10-06T11:22:19
- Images: 13, from 2 folders
- Python 3.10.19, torch 2.7.1+cu118, transformers 5.2.0, torchvision 0.22.1+cu118, accelerate 1.12.0
- Optional kernels: flash-linear-attention no, causal-conv1d no
- GPUs before loading: NVIDIA GeForce RTX 3050 6GB Laptop GPU, 5.4 of 6.4 GB free
- Analyzer md5 aba4ce4c30afeb4583dc58929ccc34d1, system prompt md5 6f7751e4a0fea9f2027077bd511fda38
- Command: `SauronEye/validate_sauron_eye.py SauronEye/photos_example --backend openai --machine-url http://172.18.254.2:1234/v1 --model qwen/qwen3-vl-8b-instruct qwen3-vl-32b-instruct qwen/qwen3.8-27b --coord-space norm1000 pixel --n 0 --compare-deepface --out SauronEye/vlm_validation/20261006_quatro_modelos/sem_raciocinio`

| | qwen/qwen3-vl-8b-instruct [norm1000] | qwen/qwen3-vl-8b-instruct [pixel] | qwen3-vl-32b-instruct [norm1000] | qwen3-vl-32b-instruct [pixel] | qwen/qwen3.8-27b [norm1000] | qwen/qwen3.8-27b [pixel] |
|---|---|---|---|---|---|---|
| Loaded | yes | yes | yes | yes | yes | yes |
| Weight files | - | - | - | - | - | - |
| Load time | 0.0 s | 0.0 s | 0.0 s | 0.0 s | 0.0 s | 0.0 s |
| GPU memory held after loading | - | - | - | - | - | - |
| Model class, dtype | - | - | - | - | - | - |
| Weights placed on | - | - | - | - | - | - |
| Image sizes | 1328x1328: 13 | 1328x1328: 13 | 1328x1328: 13 | 1328x1328: 13 | 1328x1328: 13 | 1328x1328: 13 |
| Valid records | 8 / 13 | 11 / 13 | 13 / 13 | 13 / 13 | 13 / 13 | 13 / 13 |
| No face (`[]`) | 0 | 0 | 0 | 0 | 0 | 0 |
| Rejected answers | 5 | 2 | 0 | 0 | 0 | 0 |
| Other failures | 0 | 0 | 0 | 0 | 0 | 0 |
| Answers that hit the token budget | 0 | 0 | 0 | 0 | 0 | 0 |
| Faces per valid image | 1 face(s): 8 | 1 face(s): 11 | 1 face(s): 13 | 1 face(s): 13 | 1 face(s): 13 | 1 face(s): 13 |
| Seconds per image, median | 3.35 | 2.84 | 9.83 | 9.88 | 14.05 | 14.42 |
| Seconds per image, maximum | 3.39 | 2.86 | 9.96 | 9.98 | 17.34 | 18.42 |
| Answer length in tokens, median | - | - | - | - | - | - |
| Second run identical | 2 / 4 | 2 / 4 | 4 / 4 | 2 / 4 | 4 / 4 | 4 / 4 |
| Landmarks given | 40 / 40 | 55 / 55 | 65 / 65 | 65 / 65 | 65 / 65 | 65 / 65 |
| Landmarks inside the face box | 40 / 40 | 55 / 55 | 57 / 65 | 61 / 65 | 65 / 65 | 65 / 65 |
| Person's left and right respected | 3 / 8 | 6 / 11 | 13 / 13 | 13 / 13 | 13 / 13 | 13 / 13 |
| DeepFace rows found for the images | 13 / 13 | 13 / 13 | 13 / 13 | 13 / 13 | 13 / 13 | 13 / 13 |
| Images where both report a face | 8 | 11 | 13 | 13 | 13 | 13 |
| Valid VLM record where DeepFace has no row | 0 | 0 | 0 | 0 | 0 | 0 |
| Same dominant gender | 8 / 8 | 11 / 11 | 13 / 13 | 13 / 13 | 13 / 13 | 13 / 13 |
| Same dominant race | 6 / 8 | 8 / 11 | 9 / 13 | 10 / 13 | 9 / 13 | 8 / 13 |
| Same dominant emotion | 4 / 8 | 4 / 11 | 6 / 13 | 8 / 13 | 11 / 13 | 10 / 13 |
| Same body shape | 5 / 8 | 5 / 11 | 8 / 13 | 9 / 13 | 5 / 13 | 6 / 13 |
| Age, median absolute difference | 3.5 | 6 | 0 | 1 | 4 | 4 |
| Region IoU with RetinaFace, median | 0.55 | 0.34 | 0.54 | 0.26 | 0.92 | 0.93 |
| Regions with IoU of 0.5 or more | 6 / 8 | 0 / 11 | 10 / 13 | 1 / 13 | 13 / 13 | 13 / 13 |

Rows comparing with DeepFace measure agreement between two instruments on the same images. Neither is ground truth.

## qwen/qwen3-vl-8b-instruct [norm1000]: rejected answers and failures

- 1 x The scores of 'emotion' add up to 110.4, neither 1 nor 100.
- 1 x The scores of 'emotion' add up to 109.9, neither 1 nor 100.
- 1 x The scores of 'emotion' add up to 92.4, neither 1 nor 100.
- 1 x The scores of 'emotion' add up to 110, neither 1 nor 100.
- 1 x The scores of 'race' add up to 110, neither 1 nor 100.

`SauronEye/photos_example\Generate_an_image_of_a_beautiful_woman\61.png`: The scores of 'emotion' add up to 110.4, neither 1 nor 100.

```
[
  {
    "age": 25,
    "region": {
      "x": 168,
      "y": 97,
      "w": 432,
      "h": 520,
      "left_eye": [372, 356],
      "right_eye": [324, 356],
      "nose": [348, 412],
      "mouth_left": [396, 512],
      "mouth_right": [300, 512]
    },
    "face_confidence": 0.99,
    "gender": {"Woman": 99.7, "Man": 0.3},
    "dominant_gender": "Woman",
    "emotion": {"angry": 0.4, "disgust
```

`SauronEye/photos_example\Generate_an_image_of_a_beautiful_woman\81.png`: The scores of 'emotion' add up to 109.9, neither 1 nor 100.

```
[
  {
    "age": 45,
    "region": {
      "x": 237,
      "y": 98,
      "w": 466,
      "h": 510,
      "left_eye": [432, 262],
      "right_eye": [352, 260],
      "nose": [397, 314],
      "mouth_left": [448, 368],
      "mouth_right": [346, 366]
    },
    "face_confidence": 0.99,
    "gender": {"Woman": 99.2, "Man": 0.8},
    "dominant_gender": "Woman",
    "emotion": {"angry": 1.7, "disgust
```

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\19.png`: The scores of 'emotion' add up to 92.4, neither 1 nor 100.

```
[
  {
    "age": 45,
    "region": {
      "x": 237,
      "y": 168,
      "w": 526,
      "h": 590,
      "left_eye": [432, 398],
      "right_eye": [400, 398],
      "nose": [417, 462],
      "mouth_left": [442, 550],
      "mouth_right": [392, 550]
    },
    "face_confidence": 0.99,
    "gender": {"Woman": 1.2, "Man": 98.8},
    "dominant_gender": "Man",
    "emotion": {"angry": 0.4, "disgust"
```

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\33.png`: The scores of 'emotion' add up to 110, neither 1 nor 100.

```
[
  {
    "age": 28,
    "region": {
      "x": 256,
      "y": 147,
      "w": 396,
      "h": 407,
      "left_eye": [456, 357],
      "right_eye": [380, 357],
      "nose": [420, 391],
      "mouth_left": [460, 480],
      "mouth_right": [380, 480]
    },
    "face_confidence": 0.99,
    "gender": {"Woman": 5.7, "Man": 94.3},
    "dominant_gender": "Man",
    "emotion": {"angry": 1.2, "disgust"
```

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\8.png`: The scores of 'race' add up to 110, neither 1 nor 100.

```
[
  {
    "age": 34,
    "region": {
      "x": 208,
      "y": 156,
      "w": 597,
      "h": 644,
      "left_eye": [420, 432],
      "right_eye": [480, 432],
      "nose": [450, 512],
      "mouth_left": [469, 637],
      "mouth_right": [487, 637]
    },
    "face_confidence": 0.99,
    "gender": {"Woman": 1.2, "Man": 98.8},
    "dominant_gender": "Man",
    "emotion": {"angry": 0.5, "disgust"
```

## qwen/qwen3-vl-8b-instruct [pixel]: rejected answers and failures

- 1 x The scores of 'race' add up to 106, neither 1 nor 100.
- 1 x The scores of 'emotion' add up to 140.4, neither 1 nor 100.

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\3.png`: The scores of 'race' add up to 106, neither 1 nor 100.

```
[
  {
    "age": 45,
    "region": {
      "x": 260,
      "y": 97,
      "w": 788,
      "h": 931,
      "left_eye": [508, 387],
      "right_eye": [548, 387],
      "nose": [526, 462],
      "mouth_left": [548, 576],
      "mouth_right": [508, 576]
    },
    "face_confidence": 0.99,
    "gender": {"Woman": 1.2, "Man": 98.8},
    "dominant_gender": "Man",
    "emotion": {"angry": 0.3, "disgust":
```

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\33.png`: The scores of 'emotion' add up to 140.4, neither 1 nor 100.

```
[
  {
    "age": 27,
    "region": {
      "x": 304,
      "y": 156,
      "w": 496,
      "h": 520,
      "left_eye": [508, 364],
      "right_eye": [472, 364],
      "nose": [488, 416],
      "mouth_left": [519, 504],
      "mouth_right": [467, 504]
    },
    "face_confidence": 0.99,
    "gender": {"Woman": 2.3, "Man": 97.7},
    "dominant_gender": "Man",
    "emotion": {"angry": 1.8, "disgust"
```
