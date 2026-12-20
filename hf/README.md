---
license: apache-2.0
library_name: onnx
pipeline_tag: keypoint-detection
tags:
  - tennis
  - sports
  - court-detection
  - homography
  - computer-vision
  - onnx
---

# tennis-court-detector

ONNX weights for [tennis-court-detector](https://github.com/iroblesrazzaq/tennis-court-detector). The model finds the tennis court in a landscape 16:9 image and returns a court homography, 16 named keypoints (including off-frame corners), and 11 court lines.

Part of [Open Tennis](https://github.com/Open-Tennis).

## Usage

```bash
pip install git+https://github.com/iroblesrazzaq/tennis-court-detector
```

```python
from tennis_court import CourtDetector

court = CourtDetector().detect_video("match.mp4")   # downloads court_lines_v1.onnx from this repo
print(court.ok, court.keypoints["far_left"], court.to_court([[640, 500]]))
```

## Model

- `court_lines_v1.onnx` (57 MB; fp16 weights stored, fp32 compute)
- Input `rgb`: float32 `[N, 3, 288, 512]`, RGB values 0–255, the frame resized from 16:9. Normalization is inside the graph.
- Output `line_probs`: float32 `[N, 11, 144, 256]`, sigmoid probability maps in this order: near_baseline, far_baseline, left_sideline, right_sideline, net, center, left_singles, right_singles, near_service, far_service, net_top.
- Architecture: HRNet-W32 backbone (initialized from COCO pose weights) with a stride-2 line head.
- Post-processing (line fitting, intersections, homography) lives in the Python package.

## Evaluation

89 held-out frames (1280x720 and 1920x1080), never used for training or model selection:

| Metric | Mean | Median |
|---|---|---|
| Line error (original px) | 2.1 | 1.2 |
| Keypoint error, `ok` frames (px) | 6.0 | 4.1 |

87 of 89 frames returned `ok`. The two failures (a ground-level camera and a diagonal corner view) were flagged as not `ok`.

## Training data

356 training and 43 validation frames from match videos, labeled with points along each court line. The dataset is not released.

## Limitations

Landscape 16:9 only. Diagonal corner views, ground-level cameras, and strong fisheye lenses are unreliable.

## License

Apache-2.0.
