from pathlib import Path

from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

RUN_NAME = "carparts_seg_v1"
NUM_IMAGES = 8


def find_weights(run_name):
    """Find best.pt for the run, wherever Ultralytics saved it."""
    matches = sorted(Path("runs").rglob(f"{run_name}/weights/best.pt"),
                     key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"No best.pt found for run '{run_name}' under runs/")
    return matches[0]


def main():
    weights = find_weights(RUN_NAME)
    print(f"Using weights: {weights}")
    model = YOLO(str(weights))

    data = check_det_dataset("carparts-seg.yaml")
    test_dir = Path(data["test"])
    images = sorted(test_dir.glob("*.jpg"))[:NUM_IMAGES]
    print(f"Predicting on {len(images)} test images...\n")

    results = model.predict(
        source=[str(p) for p in images],
        conf=0.4,
        save=True,
        project=str(Path("outputs").resolve()),
        name="test_predictions",
        exist_ok=True,
    )

    for r in results:
        name = Path(r.path).name
        if r.boxes is None or len(r.boxes) == 0:
            print(f"{name}: nothing detected")
            continue
        parts = [f"{model.names[int(c)]} ({conf:.2f})"
                 for c, conf in zip(r.boxes.cls, r.boxes.conf)]
        print(f"{name}: {', '.join(parts)}")

    print("\nSaved -> outputs/test_predictions/")


if __name__ == "__main__":
    main()