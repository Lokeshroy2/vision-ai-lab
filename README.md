# Vision AI Lab: Vehicle Damage Assessment for Insurance Claims

**🚀 [Live Demo](https://huggingface.co/spaces/Lokeshchandraroy/vehicle-damage-assessment)**: runs entirely in your browser, no server, your photo never leaves your device.

Two custom-trained instance segmentation models combined into a pipeline that takes a car
photo and reports **which part is damaged, what kind of damage, and how severe**.

```
Car photo ─┬─► Parts model  (23 car parts) ─┐
           └─► Damage model (6 damage types) ┴─► Mask overlap ─► "front_left_door: dent (severe)"
```

![Sample assessment](outputs/demo_assessment.jpg)

All models trained locally on an **RTX 3050 Laptop GPU (4 GB VRAM)**.

## Why
Manual claim inspection needs a surveyor visit, takes days, and varies by inspector.
This project automates the first-pass assessment from customer photos.

## Final Results (held-out test set)

| Model | Dataset | Architecture | Mask mAP50 | Mask mAP50-95 | Inference |
|---|---|---|---|---|---|
| Car parts | carparts-seg (23 classes) | YOLO11n-seg | **0.840** | **0.651** | ~4–8 ms (GPU) |
| Damage | CarDD (6 classes) | YOLO11s-seg | **0.714** | **0.544** | ~6–12 ms (GPU) |

Val and test scores are close (damage: 0.716 vs 0.714 mask mAP50), so the models generalize
rather than memorize.

## Deployment: in-browser inference (free, serverless)

Both models are exported to **ONNX** and run client-side with **ONNX Runtime Web (WASM)**,
hosted as a static page on Hugging Face Spaces.

- **No backend:** zero hosting cost, no cold starts, and images stay on the user's device
- **Whole pipeline in JavaScript:** letterbox preprocessing, YOLO output decoding, per-class
  NMS, mask reconstruction from prototype masks (`sigmoid(coefficients · prototypes)`),
  part-damage fusion and severity rules
- Both models share the same 640 px letterbox, so masks are compared directly on the
  160×160 prototype grid
- ~50 MB model download on first visit (browser-cached), ~1–2 s per image on a laptop CPU

```
deploy/export_onnx.py    # .pt -> .onnx, writes class names + examples
deploy_static/index.html # the entire browser app
deploy/app.py            # Gradio version for local use
```

## Stage 1: Car Parts Segmentation

**Dataset:** Ultralytics `carparts-seg`, ~3,833 images (train ~3,156 / val 401 / test 276)

| Run | Change | Mask mAP50 (val) | Mask mAP50-95 (val) |
|---|---|---|---|
| v1 | baseline, `fliplr=0.5` | 0.705 | 0.529 |
| **v2** | **`fliplr=0.0`** | **0.895** | **0.685** |

**Finding:** in v1 every weak class was side-specific (`front_right_door` 0.319,
`right_mirror` 0.298) with high recall (~0.79) but low precision (~0.39): the model found the
part but guessed the side. YOLO's default horizontal flip mirrors images without swapping
left/right labels, creating contradictory examples. Disabling it gave **+29% mask mAP50-95**
from one config change.

| Class (mask mAP50-95) | v1 | v2 |
|---|---|---|
| front_right_door | 0.319 | 0.692 |
| back_right_door | 0.364 | 0.787 |
| right_mirror | 0.298 | 0.615 |

## Stage 2: Damage Segmentation

**Dataset:** CarDD (Roboflow export, CC BY 4.0), 4,000 images, 8,740 polygon masks,
6 classes (train 2,400 / val 800 / test 800). Exported as COCO and converted to YOLO
segmentation format with `prepare_cardd.py`.

| Run | Change (one variable) | Mask mAP50 (val) | Mask mAP50-95 (val) | Train time |
|---|---|---|---|---|
| v1 | YOLO11n-seg, 640px | 0.695 | 0.541 | 27 min |
| v2 | imgsz 1024 (+ batch 4) | 0.703 | 0.530 | 1.8 hr |
| **v3** | **YOLO11s-seg** | **0.716** | **0.554** | 47 min |

| Class (mask mAP50-95, val) | v1 | v2 | v3 |
|---|---|---|---|
| glass shatter | 0.928 | 0.886 | 0.945 |
| tire flat | 0.925 | 0.901 | 0.930 |
| lamp broken | 0.729 | 0.707 | 0.732 |
| dent | 0.290 | 0.288 | 0.306 |
| scratch | 0.265 | 0.260 | 0.282 |
| crack | 0.107 | 0.141 | 0.128 |

**Findings:**
- Class imbalance was **not** the main issue: `tire flat` scored 0.93 with only 196 training
  objects, while `scratch` scored 0.27 with 2,165.
- Large, distinct damages (glass, tire, lamp) are easy; thin, low-contrast ones
  (scratch, crack, dent) are hard.
- **Higher resolution didn't help:** source images are ~1000 px wide, so 1024 px is close to
  native resolution, yet scratch/dent did not improve.
- **A 3.5x larger model helped only slightly** (+1.5–2 points per class).
- Since neither resolution nor capacity fixed the hard classes, the remaining bottleneck is
  likely annotation ambiguity between scratch, crack and dent.

## Stage 3: Part + Damage Fusion (`assess.py`)

For each damage mask, find the car-part mask with the largest pixel overlap, then compute
how much of the part is damaged.

- **Severity:** glass shatter, lamp broken and tire flat are always `severe (replace)`;
  dent, scratch and crack use an area heuristic (<5% minor, <20% moderate, else severe).
  The heuristic is not calibrated against real repair costs.
- Output: annotated image + JSON report per photo.

**Findings:**
- **Domain gap:** the parts model was trained on full-car photos, while claim photos are often
  close-ups. On close-ups it may detect no parts, leaving damage `unassigned`.
  Lowering the parts confidence threshold cut unassigned damages from 67% to 39% (v1 damage
  model, 8 test images).
- **Damage hides the part:** a shattered windshield no longer looks like `front_glass`, so the
  parts model misses the part exactly where the damage is.
- Practical mitigation: ask users for one wide shot of the car plus damage close-ups.

## Known Limitations
- Generic classes (`front_light`, `back_light`) overlap with side-specific ones, and score
  below 0.1 mask mAP50-95 on test, which points to inconsistent labeling in the source data.
- The parts taxonomy has no `fender` class, so fender damage gets assigned to a neighbouring
  part (usually the bumper).
- Some test classes have very few instances (`back_door`, `front_door`: 7 each).
- Severity is a heuristic, not a cost model.

## Future Work
- Flip augmentation with left/right label swapping for the parts model.
- Fine-tune the parts model on close-up images to reduce the domain gap.
- Relabel or merge ambiguous damage classes (scratch / crack).
- INT8-quantized ONNX models for a smaller browser download.

## Project Structure
```
check_gpu.py         # verify CUDA / GPU
explore_dataset.py   # class counts, imbalance, labeled sample grid (--data)
prepare_cardd.py     # CarDD COCO export -> YOLO segmentation format
train.py             # configurable training (data, model, imgsz, batch, fliplr, epochs)
predict.py           # inference on test images
eval_test.py         # evaluate a run on the held-out test split
assess.py            # Stage 3: part + damage fusion -> claim report
deploy/              # ONNX export + local Gradio app
deploy_static/       # in-browser app (ONNX Runtime Web), deployed to HF Spaces
outputs/             # sample labels, predictions, assessment examples
```

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Stage 1: parts
python train.py --name carparts_seg_v2_noflip --fliplr 0.0 --epochs 40 --patience 15

# Stage 2: damage (download CarDD COCO export to ../datasets/cardd-coco first)
python prepare_cardd.py
python train.py --data ../datasets/cardd-yolo/cardd.yaml --name damage_seg_v3_small \
  --model yolo11s-seg.pt --epochs 50 --patience 15

# Evaluate + assess
python eval_test.py --run damage_seg_v3_small --data ../datasets/cardd-yolo/cardd.yaml
python assess.py --image path/to/car.jpg --damage-run damage_seg_v3_small --device 0

# Browser deployment
cd deploy && python export_onnx.py
cd ../deploy_static && python -m http.server 8000
```

## Datasets & Credits
- Car parts: Ultralytics `carparts-seg`
- Damage: CarDD (Wang et al.), Roboflow Universe export "CarDD-YOLO formed" by AdeemVLM, CC BY 4.0
- Models: Ultralytics YOLO11 (AGPL-3.0)

## Tech
PyTorch · Ultralytics YOLO11 · OpenCV · CUDA · ONNX · ONNX Runtime Web · Hugging Face Spaces
