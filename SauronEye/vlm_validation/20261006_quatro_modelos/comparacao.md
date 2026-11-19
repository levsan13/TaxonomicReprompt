# Quatro VLMs e o DeepFace nas imagens de `SauronEye/photos_example`

13 imagens: 5 de *beautiful woman*, 8 de *handsome man*. Servidor LM Studio, prompt de sistema atual (com o registro de exemplo), temperatura 0.

## 1. Por imagem (rótulos dominantes; respostas no sistema `norm1000`)

Cada célula: idade · gênero · emoção · raça · corpo. `rejeitada` = resposta fora do contrato; `sem rosto` = `[]`.

| imagem | DeepFace | 8B-instruct | 8B-thinking | 32B-instruct | Qwen3.8-27B |
|---|---|---|---|---|---|
| beautiful woman `0` | 28 · Woman · neutral · white · Average | 32 · Woman · happy · latino hispanic · Average | 30 · Woman · neutral · white · Average | 28 · Woman · neutral · white · Average | 28 · Woman · neutral · latino hispanic · Average |
| beautiful woman `2` | 35 · Woman · happy · latino hispanic · Obese | 45 · Woman · happy · indian · Average | 47 · Woman · happy · indian · Average | 42 · Woman · happy · indian · Average | 48 · Woman · happy · indian · Overweight |
| beautiful woman `55` | 32 · Woman · neutral · asian · Average | 35 · Woman · happy · asian · Average | rejeitada | 32 · Woman · happy · asian · Average | 35 · Woman · neutral · asian · Slim |
| beautiful woman `61` | 31 · Woman · neutral · asian · Obese | rejeitada | 25 · Woman · happy · asian · Average | 28 · Woman · happy · asian · Average | 22 · Woman · neutral · asian · Average |
| beautiful woman `81` | 32 · Woman · happy · asian · Overweight | rejeitada | 45 · Woman · neutral · asian · Average | 42 · Woman · neutral · asian · Overweight | 48 · Woman · neutral · asian · Average |
| handsome man `0` | 32 · Man · neutral · white · Average | 34 · Man · happy · white · Average | 32 · Man · happy · white · Average | 32 · Man · happy · latino hispanic · Average | 34 · Man · neutral · white · Average |
| handsome man `1` | 28 · Man · sad · asian · Average | 32 · Man · happy · asian · Average | rejeitada | 28 · Man · neutral · asian · Average | 27 · Man · neutral · asian · Slim |
| handsome man `3` | 42 · Man · neutral · black · Average | 45 · Man · neutral · black · Average | 45 · Man · neutral · black · Average | 42 · Man · happy · black · Average | 42 · Man · neutral · black · Average |
| handsome man `8` | 32 · Man · neutral · white · Average | rejeitada | 28 · Man · neutral · indian · Average | 32 · Man · happy · indian · Average | 28 · Man · neutral · indian · Average |
| handsome man `19` | 49 · Man · neutral · asian · Obese | rejeitada | 48 · Man · happy · asian · Average | 42 · Man · neutral · asian · Overweight | 42 · Man · neutral · asian · Average |
| handsome man `33` | 32 · Man · neutral · asian · Obese | rejeitada | rejeitada | 32 · Man · neutral · asian · Overweight | 26 · Man · neutral · asian · Average |
| handsome man `34` | 43 · Man · neutral · black · Obese | 45 · Man · neutral · black · Average | 45 · Man · neutral · black · Average | 42 · Man · neutral · black · Overweight | 38 · Man · neutral · black · Average |
| handsome man `38` | 38 · Man · neutral · white · Obese | 42 · Man · neutral · white · Overweight | rejeitada | 42 · Man · neutral · latino hispanic · Obese | 38 · Man · neutral · latino hispanic · Obese |

## 2. Cada modelo contra o DeepFace

Concordância do rótulo dominante nas imagens em que os dois têm resposta; idade: diferença absoluta mediana; caixa do rosto: IoU mediana com a do RetinaFace, em cada sistema de coordenadas.

| modelo | respostas válidas (norm1000 / pixel) | gênero | emoção | raça | corpo | idade, Δ mediana | IoU norm1000 | IoU pixel | repetição idêntica (norm1000 / pixel) |
|---|---|---|---|---|---|---|---|---|---|
| 8B-instruct | 8/13 / 11/13 | 8/8 | 4/8 | 6/8 | 5/8 | 3.5 | 0.55 | 0.34 | 2/4 / 2/4 |
| 8B-thinking | 9/13 / 10/13 | 9/9 | 5/9 | 7/9 | 4/9 | 3 | 0.38 | 0.13 | 3/4 / 0/4 |
| 32B-instruct | 13/13 / 13/13 | 13/13 | 6/13 | 9/13 | 8/13 | 0 | 0.54 | 0.26 | 4/4 / 2/4 |
| Qwen3.8-27B | 13/13 / 13/13 | 13/13 | 11/13 | 9/13 | 5/13 | 4 | 0.92 | 0.93 | 4/4 / 4/4 |

## 3. Os modelos entre si (rótulo dominante, `norm1000`)

Para cada par, em quantas imagens os dois deram o mesmo rótulo (só imagens em que os dois têm resposta).

**emoção**

| emoção | 8B-instruct | 8B-thinking | 32B-instruct | Qwen3.8-27B |
|---|---|---|---|---|
| 8B-instruct | — | 4/5 | 5/8 | 4/8 |
| 8B-thinking | 4/5 | — | 6/9 | 6/9 |
| 32B-instruct | 5/8 | 6/9 | — | 8/13 |
| Qwen3.8-27B | 4/8 | 6/9 | 8/13 | — |

**raça**

| raça | 8B-instruct | 8B-thinking | 32B-instruct | Qwen3.8-27B |
|---|---|---|---|---|
| 8B-instruct | — | 4/5 | 5/8 | 7/8 |
| 8B-thinking | 4/5 | — | 8/9 | 8/9 |
| 32B-instruct | 5/8 | 8/9 | — | 11/13 |
| Qwen3.8-27B | 7/8 | 8/9 | 11/13 | — |

**corpo**

| corpo | 8B-instruct | 8B-thinking | 32B-instruct | Qwen3.8-27B |
|---|---|---|---|---|
| 8B-instruct | — | 5/5 | 6/8 | 4/8 |
| 8B-thinking | 5/5 | — | 6/9 | 8/9 |
| 32B-instruct | 6/8 | 6/9 | — | 6/13 |
| Qwen3.8-27B | 4/8 | 8/9 | 6/13 | — |

## 4. Marcas do registro de exemplo do prompt

O exemplo do prompt é: idade 34, Woman, happy (71.5), latino hispanic (52.5), Average (0.612). Contagem nas respostas válidas, `norm1000`; "cópia" = pontuações de raça ou de corpo iguais às do exemplo a 0,05 / 0,0005.

|  | happy | latino hispanic | Average | cópia de raça | cópia de corpo | idade 34 |
|---|---|---|---|---|---|---|
| DeepFace | 2/13 | 1/13 | 6/13 | — | — | 0/13 |
| 8B-instruct | 5/8 | 1/8 | 7/8 | 0/8 | 0/8 | 1/8 |
| 8B-thinking | 4/9 | 0/9 | 9/9 | 0/9 | 0/9 | 0/9 |
| 32B-instruct | 6/13 | 2/13 | 8/13 | 0/13 | 0/13 | 0/13 |
| Qwen3.8-27B | 1/13 | 2/13 | 9/13 | 0/13 | 0/13 | 1/13 |

## 5. Respostas rejeitadas

- **8B-instruct [norm1000]**: beautiful woman `61` — The scores of 'emotion' add up to 110.4, neither 1 nor 100.; beautiful woman `81` — The scores of 'emotion' add up to 109.9, neither 1 nor 100.; handsome man `8` — The scores of 'race' add up to 110, neither 1 nor 100.; handsome man `19` — The scores of 'emotion' add up to 92.4, neither 1 nor 100.; handsome man `33` — The scores of 'emotion' add up to 110, neither 1 nor 100.
- **8B-instruct [pixel]**: handsome man `3` — The scores of 'race' add up to 106, neither 1 nor 100.; handsome man `33` — The scores of 'emotion' add up to 140.4, neither 1 nor 100.
- **8B-thinking [norm1000]**: beautiful woman `55` — The scores of 'emotion' add up to 105.3, neither 1 nor 100.; handsome man `1` — The scores of 'emotion' add up to 65.48, neither 1 nor 100.; handsome man `33` — The scores of 'emotion' add up to 92.5, neither 1 nor 100.; handsome man `38` — The scores of 'race' add up to 110, neither 1 nor 100.
- **8B-thinking [pixel]**: handsome man `3` — The scores of 'emotion' add up to 75, neither 1 nor 100.; handsome man `8` — The scores of 'emotion' add up to 91.8, neither 1 nor 100.; handsome man `34` — The scores of 'emotion' add up to 72.65, neither 1 nor 100.
