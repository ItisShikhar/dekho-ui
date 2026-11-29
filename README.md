# Dekho UI Models

**Family of small models for local screen understanding. Agentic vision that runs on your device.**

Dekho UI labels cropped icons. Pair it with a UI detector and OCR to give an agent a text map with icon labels, visible text, and their positions on the screen.

Agents can use this compact map in place of a screenshot. This can reduce token use, cut API costs, and speed up screen understanding.

**Models on Hugging Face:** [Dekho UI CLIP](https://huggingface.co/shikhar-cs-eng/dekho-ui-clip) · [Dekho UI Classify Small](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-small) · [Dekho UI Classify Medium](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-medium)

## Screenshot examples

Each model ranks labels for the detected icon crops.

| Model                                                                                                                                 | Apple Music                                                                                                                                                                                                   | Spotify                                                                                                                                                                                               |
| ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Dekho UI CLIP](https://huggingface.co/shikhar-cs-eng/dekho-ui-clip/tree/v1.0.0) (143.6 MB ONNX, 35.82M params)                       | ![Dekho UI CLIP on Apple Music](https://huggingface.co/shikhar-cs-eng/dekho-ui-clip/resolve/v1.0.0/screenshots/dekho-ui-clip-apple-music-padded-outlines-top-three-demo.png)                                  | ![Dekho UI CLIP on Spotify](https://huggingface.co/shikhar-cs-eng/dekho-ui-clip/resolve/v1.0.0/screenshots/dekho-ui-clip-spotify-padded-outlines-top-three-demo.png)                                  |
| [Dekho UI Classify Small](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-small/tree/v1.0.0) (84.3 MB ONNX, 21.07M params)    | ![Dekho UI Classify Small on Apple Music](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-small/resolve/v1.0.0/screenshots/dekho-ui-classify-small-apple-music-padded-outlines-top-three-demo.png)    | ![Dekho UI Classify Small on Spotify](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-small/resolve/v1.0.0/screenshots/dekho-ui-classify-small-spotify-padded-outlines-top-three-demo.png)    |
| [Dekho UI Classify Medium](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-medium/tree/v1.0.0) (107.9 MB ONNX, 27.01M params) | ![Dekho UI Classify Medium on Apple Music](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-medium/resolve/v1.0.0/screenshots/dekho-ui-classify-medium-apple-music-padded-outlines-top-three-demo.png) | ![Dekho UI Classify Medium on Spotify](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-medium/resolve/v1.0.0/screenshots/dekho-ui-classify-medium-spotify-padded-outlines-top-three-demo.png) |

## Highlights

- **Dekho UI CLIP** found an accepted label in its top five for **88.24%** of held-out test icons, compared with **57.72%** for base MobileCLIP2-S2.
- **Dekho UI Classify Small** is the fastest of the three, averaging **6.34 ms per crop** in the shared CPU benchmark.
- **Dekho UI Classify Medium** gives you higher classifier recall and averaged **12.01 ms per crop** in the same CPU benchmark.

**CLIP** stands for **Contrastive Language-Image Pre-training**. Dekho turns an icon crop into a vector and ranks labels by comparing it with their precomputed text vectors.

## Use cases

- Label icon-only controls for a desktop agent.
- Add a visual fallback when an app exposes incomplete Windows UI Automation or macOS Accessibility metadata.
- Produce a shortlist of labels for reviewing ambiguous icons.

## Release benchmarks

CLIP recall was measured on 1,386 held-out icons. See the classifier model cards for their evaluation details.

![UI icon recognition performance across the three Dekho releases](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-small/resolve/v1.0.0/charts/dekho-ui-icon-recognition-v1.0.0.png)

![Tensor size and CPU and NVIDIA L40S inference latency](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-small/resolve/v1.0.0/charts/dekho-ui-classify-deployment-modal-v1.0.0.png)

<details>
<summary>Dekho UI CLIP vs. base MobileCLIP2-S2</summary>

Both models ranked the same catalog on the same held-out icons.

![Recall for Dekho UI CLIP and base MobileCLIP2-S2](charts/dekho-ui-clip-vs-mobileclip2-s2-v1.0.0.png)

</details>

<details>
<summary>Dekho UI Classify Small vs. frozen MobileNetV4 Small</summary>

The baseline uses a frozen MobileNetV4 backbone with a trained icon head. The scores come from separate tests.

![Dekho UI Classify Small and the frozen Small backbone](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-small/resolve/v1.0.0/charts/dekho-ui-classify-small-icon-classification-v1.0.0.png)

</details>

<details>
<summary>Dekho UI Classify Medium vs. frozen MobileNetV4 Medium</summary>

The baseline uses a frozen MobileNetV4 backbone with a trained icon head. The scores come from separate tests.

![Dekho UI Classify Medium and the frozen Medium backbone](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-medium/resolve/v1.0.0/charts/dekho-ui-classify-medium-icon-classification-v1.0.0.png)

</details>

## Run on CPU

Use Python 3.11 or newer. From this repo, install the dependencies and pass a tight crop of one icon. Replace the example path with your own image.
```bash
python -m pip install -r requirements.txt
python dekho.py predict path/to/icon-crop.png --model small
```

Use `--model medium` or `--model clip` to try another model. The first run downloads the published `v1.0.0` checkpoint and label files from Hugging Face. To use a downloaded bundle offline, pass `--release-dir path/to/bundle`. Each result shows a label and a ranking score.

### ONNX Runtime

Use these FP32 models in ONNX Runtime.

- [Dekho UI CLIP](https://huggingface.co/shikhar-cs-eng/dekho-ui-clip/resolve/4c32dc5fca7897bfe52aed18188e7139c902b01a/onnx/dekho-ui-clip.onnx) (143.6 MB, 256 × 256 input)
- [Dekho UI Classify Small](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-small/resolve/23fe54cee7bcece550dc3597a08e4b5ccaf0b154/onnx/dekho-ui-classify-small.onnx) (84.3 MB, 96 × 96 input)
- [Dekho UI Classify Medium](https://huggingface.co/shikhar-cs-eng/dekho-ui-classify-medium/resolve/671555a787863a66a9aacb0f5c126717022983b7/onnx/dekho-ui-classify-medium.onnx) (107.9 MB, 96 × 96 input)

Each graph takes one preprocessed float32 RGB crop as `pixels` in `[1, 3, height, width]` order. Use the matching `preprocessing.json` and `labels.json` from the model repo.

> **Classifiers:** Apply sigmoid to the logits in label order.
>
> **CLIP:** L2-normalize the 512D image embedding and rank it against the bundled text vectors.

## Benchmark on your own crops

Save one crop and its accepted labels per line in `crops.jsonl`. Paths are relative to the manifest.
```json
{"image":"crops/search.png","labels":["search","magnifying glass"]}
```
```bash
python dekho.py benchmark crops.jsonl --model small --threads 4
```
Reports catalog coverage, Recall@1/2/5 on covered crops, and mean and p95 CPU latency per crop. Timing excludes image decoding and warm-up. Use the same crops and hardware to compare models.

[Shared deployment results](https://huggingface.co/shikhar-cs-eng/dekho-ui-clip/blob/v1.0.0/benchmarks/dekho-deployment-benchmark.json) · [CLIP full-catalog results](https://huggingface.co/shikhar-cs-eng/dekho-ui-clip/blob/v1.0.0/benchmarks/clip-full-catalog-comparison.json)

Fine-tuned by [Shikhar Srivastava](https://www.linkedin.com/in/itisshikhar/).

## Licensing

- **Repository code and Dekho UI Classify Small and Medium weights** use [Apache 2.0](LICENSE).
- **Dekho UI CLIP weights and bundled text vectors** follow the [Apple Machine Learning Research Model License Agreement](https://huggingface.co/shikhar-cs-eng/dekho-ui-clip/blob/v1.0.0/LICENSE) for non-commercial research.
