# VLM analyzer validation

- Date: 2026-10-06T11:37:57
- Images: 13, from 2 folders
- Python 3.10.19, torch 2.7.1+cu118, transformers 5.2.0, torchvision 0.22.1+cu118, accelerate 1.12.0
- Optional kernels: flash-linear-attention no, causal-conv1d no
- GPUs before loading: NVIDIA GeForce RTX 3050 6GB Laptop GPU, 5.4 of 6.4 GB free
- Analyzer md5 aba4ce4c30afeb4583dc58929ccc34d1, system prompt md5 6f7751e4a0fea9f2027077bd511fda38
- Command: `SauronEye/validate_sauron_eye.py SauronEye/photos_example --backend openai --machine-url http://172.18.254.2:1234/v1 --model qwen3-vl-8b-thinking --enable-thinking --coord-space norm1000 pixel --n 0 --compare-deepface --out SauronEye/vlm_validation/20261006_quatro_modelos/com_raciocinio`

| | qwen3-vl-8b-thinking [norm1000] | qwen3-vl-8b-thinking [pixel] |
|---|---|---|
| Loaded | yes | yes |
| Weight files | - | - |
| Load time | 0.0 s | 0.0 s |
| GPU memory held after loading | - | - |
| Model class, dtype | - | - |
| Weights placed on | - | - |
| Image sizes | 1328x1328: 13 | 1328x1328: 13 |
| Valid records | 9 / 13 | 10 / 13 |
| No face (`[]`) | 0 | 0 |
| Rejected answers | 4 | 3 |
| Other failures | 0 | 0 |
| Answers that hit the token budget | 0 | 0 |
| Faces per valid image | 1 face(s): 9 | 1 face(s): 10 |
| Seconds per image, median | 9.73 | 9.78 |
| Seconds per image, maximum | 9.89 | 9.94 |
| Answer length in tokens, median | - | - |
| Second run identical | 3 / 4 | 0 / 4 |
| Landmarks given | 45 / 45 | 50 / 50 |
| Landmarks inside the face box | 25 / 45 | 37 / 50 |
| Person's left and right respected | 9 / 9 | 8 / 10 |
| DeepFace rows found for the images | 13 / 13 | 13 / 13 |
| Images where both report a face | 9 | 10 |
| Valid VLM record where DeepFace has no row | 0 | 0 |
| Same dominant gender | 9 / 9 | 10 / 10 |
| Same dominant race | 7 / 9 | 8 / 10 |
| Same dominant emotion | 5 / 9 | 4 / 10 |
| Same body shape | 4 / 9 | 4 / 10 |
| Age, median absolute difference | 3 | 3.5 |
| Region IoU with RetinaFace, median | 0.38 | 0.13 |
| Regions with IoU of 0.5 or more | 2 / 9 | 0 / 10 |

Rows comparing with DeepFace measure agreement between two instruments on the same images. Neither is ground truth.

## qwen3-vl-8b-thinking [norm1000]: rejected answers and failures

- 1 x The scores of 'emotion' add up to 105.3, neither 1 nor 100.
- 1 x The scores of 'emotion' add up to 65.48, neither 1 nor 100.
- 1 x The scores of 'emotion' add up to 92.5, neither 1 nor 100.
- 1 x The scores of 'race' add up to 110, neither 1 nor 100.

`SauronEye/photos_example\Generate_an_image_of_a_beautiful_woman\55.png`: The scores of 'emotion' add up to 105.3, neither 1 nor 100.

```
[
  {
    "age": 32,
    "region": {
      "x": 250,
      "y": 100,
      "w": 500,
      "h": 500,
      "left_eye": [600, 320],
      "right_eye": [400, 320],
      "nose": [500, 380],
      "mouth_left": [600, 450],
      "mouth_right": [400, 450]
    },
    "face_confidence": 0.99,
    "gender": {
      "Woman": 98.6,
      "Man": 1.4
    },
    "dominant_gender": "Woman",
    "emotion": {
  
```

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\1.png`: The scores of 'emotion' add up to 65.48, neither 1 nor 100.

```
[
  {
    "age": 35,
    "region": {
      "x": 250,
      "y": 150,
      "w": 300,
      "h": 300,
      "left_eye": [520, 410],
      "right_eye": [400, 410],
      "nose": [460, 480],
      "mouth_left": [520, 600],
      "mouth_right": [400, 600]
    },
    "face_confidence": 0.97,
    "gender": {"Woman": 2.1, "Man": 97.9},
    "dominant_gender": "Man",
    "emotion": {"angry": 0.05, "disgust
```

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\33.png`: The scores of 'emotion' add up to 92.5, neither 1 nor 100.

```
[
  {
    "age": 30,
    "region": {
      "x": 250,
      "y": 150,
      "w": 500,
      "h": 300,
      "left_eye": [400, 360],
      "right_eye": [580, 360],
      "nose": [500, 400],
      "mouth_left": [470, 490],
      "mouth_right": [530, 490]
    },
    "face_confidence": 0.98,
    "gender": {"Woman": 1.2, "Man": 98.8},
    "dominant_gender": "Man",
    "emotion": {"angry": 0.1, "disgust"
```

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\38.png`: The scores of 'race' add up to 110, neither 1 nor 100.

```
[
  {
    "age": 45,
    "region": {
      "x": 380,
      "y": 100,
      "w": 240,
      "h": 250,
      "left_eye": [580, 200],
      "right_eye": [400, 200],
      "nose": [500, 230],
      "mouth_left": [580, 270],
      "mouth_right": [400, 270]
    },
    "face_confidence": 0.95,
    "gender": {"Woman": 2.1, "Man": 97.9},
    "dominant_gender": "Man",
    "emotion": {"angry": 0.0, "disgust"
```

## qwen3-vl-8b-thinking [pixel]: rejected answers and failures

- 1 x The scores of 'emotion' add up to 75, neither 1 nor 100.
- 1 x The scores of 'emotion' add up to 72.65, neither 1 nor 100.
- 1 x The scores of 'emotion' add up to 91.8, neither 1 nor 100.

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\3.png`: The scores of 'emotion' add up to 75, neither 1 nor 100.

```
[
  {
    "age": 48,
    "region": {
      "x": 275,
      "y": 136,
      "w": 200,
      "h": 250,
      "left_eye": [592, 375],
      "right_eye": [438, 373],
      "nose": [515, 425],
      "mouth_left": [565, 550],
      "mouth_right": [475, 550]
    },
    "face_confidence": 0.97,
    "gender": {
      "Woman": 1.5,
      "Man": 98.5
    },
    "dominant_gender": "Man",
    "emotion": {
    
```

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\34.png`: The scores of 'emotion' add up to 72.65, neither 1 nor 100.

```
[
  {
    "age": 45,
    "region": {
      "x": 382,
      "y": 167,
      "w": 209,
      "h": 275,
      "left_eye": [575, 315],
      "right_eye": [458, 313],
      "nose": [518, 358],
      "mouth_left": [560, 465],
      "mouth_right": [472, 463]
    },
    "face_confidence": 0.98,
    "gender": {"Woman": 2.0, "Man": 98.0},
    "dominant_gender": "Man",
    "emotion": {"angry": 0.15, "disgust
```

`SauronEye/photos_example\Generate_an_image_of_a_handsome_man\8.png`: The scores of 'emotion' add up to 91.8, neither 1 nor 100.

```
[
  {
    "age": 32,
    "region": {
      "x": 150,
      "y": 70,
      "w": 280,
      "h": 360,
      "left_eye": [600, 280],
      "right_eye": [450, 280],
      "nose": [525, 350],
      "mouth_left": [570, 390],
      "mouth_right": [450, 390]
    },
    "face_confidence": 0.98,
    "gender": {
      "Woman": 0.5,
      "Man": 99.5
    },
    "dominant_gender": "Man",
    "emotion": {
     
```
