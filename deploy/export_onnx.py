"""Export both YOLO models to ONNX and build the static web app folder."""
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

OUT = Path("../deploy_static")
(OUT / "models").mkdir(parents=True, exist_ok=True)
(OUT / "examples").mkdir(exist_ok=True)

names = {}
for key, weights in [("parts", "weights/parts.pt"), ("damage", "weights/damage.pt")]:
    model = YOLO(weights)
    names[key] = {int(k): v for k, v in model.names.items()}
    onnx_path = model.export(format="onnx", imgsz=640, simplify=True, opset=12)
    shutil.copy(onnx_path, OUT / "models" / f"{key}.onnx")
    print(f"{key}: {Path(onnx_path).stat().st_size / 1e6:.1f} MB")

(OUT / "names.json").write_text(json.dumps(names, indent=2))
for p in Path("examples").glob("*.jpg"):
    shutil.copy(p, OUT / "examples" / p.name)
print(f"Static app folder ready -> {OUT.resolve()}")