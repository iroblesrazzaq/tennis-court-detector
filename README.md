# tennis-court-detector

Find the tennis court in an image or a fixed-camera video. You get:

- a **homography** that maps image pixels to court meters and back,
- **16 named court keypoints** in image pixels, including corners that fall outside the frame,
- the **11 court lines** the model sees, each with a confidence.

It runs on CPU with `onnxruntime`, `numpy`, and `opencv`, with no PyTorch needed, in about 0.3 s per frame on an Apple M2 Pro.

Part of [Open Tennis](https://github.com/Open-Tennis), a community for open-source tennis projects, datasets, and models.

## Install

```bash
pip install git+https://github.com/iroblesrazzaq/tennis-court-detector
```

The model (57 MB) downloads from [Hugging Face](https://huggingface.co/iroblesrazzaq/tennis-court-detector) on first use and is cached in `~/.cache/tennis-court-detector` (override with `TENNIS_COURT_CACHE`).

## Quick start

```python
import cv2
from tennis_court import CourtDetector

det = CourtDetector()

frame = cv2.imread("frame.jpg")
court = det.detect(frame)                        # numpy arrays are BGR by default; pass color="rgb" otherwise
court = det.detect_video("match.mp4")            # fixed camera: averages 8 frames, so players hide fewer lines

if court.ok:
    court.keypoints["far_left"]                  # Keypoint(x=..., y=..., confidence=..., in_frame=..., detected=...)
    court.to_court([[640, 500]])                 # image px -> court meters, e.g. where a player's feet are
    court.to_image([[0.0, 6.40]])                # court meters -> image px (here: the far T)
    cv2.imwrite("court.jpg", court.draw(frame))
    court.to_json("court.json")
```

Command line:

```bash
tennis-court detect match.mp4 --out court.json --viz court.jpg
```

The command exits with 1 when no court is found with confidence (`"ok": false`).

## Output

### Court coordinates

Meters, ITF dimensions. The origin is on the ground at the center of the net, **+x points right as seen from the camera**, and **+y points toward the far baseline**. "Near"/"far" and "left"/"right" always mean relative to the camera.

```
                 far_left  far_singles_left    far_singles_right  far_right     y = +11.885
                    |            |                    |             |
                    |   far_service_left ──far_t── far_service_right|           y = +6.40
                    |            |          |         |             |
            net_left ═══════════════════════════════════════════ net_right       y = 0
                    |            |          |         |             |
                    |  near_service_left ─near_t─ near_service_right|           y = -6.40
                    |            |                    |             |
                near_left  near_singles_left  near_singles_right  near_right    y = -11.885
           x = -5.485       -4.115                  +4.115        +5.485
```

### Fields

| Field | Meaning |
|---|---|
| `ok` | `True` when the court was found with confidence. Check this first. |
| `homography` | 3x3, image px → court meters (`court_to_image` is the inverse). |
| `keypoints[name]` | `x`, `y` in original image px from the fitted homography, so every keypoint is filled in even if its lines were hidden. `detected` says whether its two lines were actually seen and agreed with the fit. `confidence` is the weaker line's fit confidence (0 if not detected). `in_frame` is `False` for points outside the image, which is normal for near corners. |
| `lines[name]` | `(a, b, c)` with `a·x + b·y + c = 0` in image px, plus a confidence, or `None` if not found. Lines: `near_baseline`, `far_baseline`, `left_sideline`, `right_sideline`, `net` (where the net meets the ground), `center`, `left_singles`, `right_singles`, `near_service`, `far_service`, `net_top` (the net tape; not on the ground). |
| `reprojection_error_px` | Mean distance between detected intersections and the fitted court. |
| `inlier_ratio` | Share of detected intersections that agree with the fitted court. Low values mean a bad fit. |

`court.to_json()` writes all of this, tagged `"format": "tennis-court-detector/v1"`.

## Input

- **Any resolution, landscape 16:9 only.** Frames are resized to the model's 512x288 input internally, and results come back in your original pixels. Other aspect ratios trigger a warning, because v1 was trained and tested on 16:9 only.
- **Video:** `detect_video` assumes the camera does not move and returns one court for the whole video. For a moving camera, call `detect` per frame.

## Accuracy

Measured on 89 held-out frames (1280x720 and 1920x1080, from a mix of match videos, mostly filmed from behind a baseline) that were never used for training or model selection:

| Metric | Mean | Median |
|---|---|---|
| Line error (perpendicular distance to the labeled line, original px) | 2.1 px | 1.2 px |
| Keypoint error (corners and net posts, frames with `ok=True`) | 6.0 px | 4.1 px |

87 of 89 frames returned `ok=True`. The other two were genuine failures and were correctly flagged: a camera at ground level, and a diagonal view from the court corner.

### Known limitations

- Diagonal views from a court corner, cameras at ground level, and strong fisheye lenses are unreliable. Check `ok` and `inlier_ratio`.
- Lens distortion bends straight lines, and the model fits straight lines, so wide-angle phone footage loses some accuracy near the frame edges.
- Courts with overlapping pickleball lines were not specifically tested.

## How it works

An HRNet-W32 backbone (initialized from COCO pose weights) predicts one probability map per court line at half the input resolution. A weighted RANSAC and total-least-squares fit turns each map into a straight line, the lines are intersected into keypoints, and a RANSAC homography to the ITF court model cleans them up and fills in anything hidden or off-frame. Predicting lines instead of regressing points directly cut the median corner error from 21 px to 5 px during development.

## License

Apache-2.0 for both the code and the model weights. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
