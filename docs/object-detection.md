# Optional Object Detection (v0.3+)

## What it does

CINEMA OS can run a pretrained object detector on sampled video frames. The default backend is `facebook/detr-resnet-50` through Hugging Face Transformers.

The model card identifies the checkpoint as an object detector trained on COCO 2017 and lists its license as Apache-2.0. It predicts supported COCO object categories. It does not understand film-specific character roles, story importance, actor identity, or the director's intended subject. See the [model card](https://huggingface.co/facebook/detr-resnet-50).

The adapter reports:
- Class label and confidence score.
- Pixel and normalized `xyxy` bounding boxes.
- Normalized box center and coarse 3×3 frame region.
- Bounding-box area fraction.
- Largest person/object box candidates.
- Class observation counts per sampled frame and optional shot interval.
- In v0.4, temporary tracks linked across adjacent sampled frames using same-class IoU and center-distance association.
- Relative person-size-in-frame hints based on person-box height.

The phrase *person candidate* means only that the model emitted the COCO `person` label. It does not identify a real person.

## Install on Windows

Install a PyTorch build that matches your Python and CUDA environment using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). CINEMA OS deliberately does not force-install a PyTorch wheel because CPU/CUDA packages and supported accelerator combinations vary.

Then, from the repository root:

```powershell
python -m pip install -e ".[vision,detection,dev]"
python -m pytest
```

The `detection` extra installs Transformers, Pillow, and safetensors. PyTorch must already be installed.

## First run

```powershell
cinema-os analyze "D:\Footage\scene.mp4" --detect-objects --detection-device cuda --detection-sample-rate 0.5 --output "reports\scene-analysis.json"
```

On first use, Transformers downloads the model configuration, processor, and safetensors weights from Hugging Face and caches them. The repository does not store model weights.

## Temporal association

v0.4 associates same-class boxes between adjacent sampled frames using a greedy score based on IoU and normalized center distance. It adds temporary `track_id` values, timestamped center trajectories, mean confidence, mean box area, and approximate duration.

This is not person re-identification or an appearance-embedding tracker. IDs can fragment or switch when people cross, occlude, leave frame, or move significantly between samples. A 0.5 FPS detector sampling rate is sparse for tracking; raise it only after measuring throughput and quality on your machine.

`person_size_in_frame_hint` describes the relative height of the detected person box. It is not a standardized cinematic shot-size label such as wide, medium, or close-up.

## Performance notes

Object detection runs in a separate pass after the base analysis so that the classical-CV workflow remains independent. A 0.5 FPS default is intentionally conservative. Model inference speed depends on model, image size, device, CUDA/PyTorch build, and source video.

The analysis frame is downscaled to the base `--max-width` setting (default 640) before detection. This may reduce small-object recall. Raising width and sample rate increases processing time and GPU/CPU memory use.

## Limitations and responsible use

- A detector bounding box is not identity tracking or subject re-identification.
- The largest box is not guaranteed to be the primary narrative subject.
- COCO class vocabulary is limited and not tailored to film production.
- Occlusion, motion blur, low light, unusual costumes, distant subjects, animation, VFX, and out-of-domain scenes can reduce detection quality.
- Confidence values are model scores, not calibrated probabilities that the detection is correct.
- Evaluate with a labeled dataset representative of the actual cinematography use case before relying on outputs.
