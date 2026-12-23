"""Gradio demo: vehicle damage assessment (car parts + damage segmentation)."""
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

from assess import draw, severity, summarize, to_masks

PARTS = YOLO("weights/parts.pt")
DAMAGE = YOLO("weights/damage.pt")
PARTS_CONF, DAMAGE_CONF, MIN_OVERLAP = 0.25, 0.35, 0.2
HEADERS = ["Part", "Damage", "Confidence", "% of part", "Severity"]


def assess_image(image):
    if image is None:
        return None, [], {}
    img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    shape = img.shape[:2]

    parts = to_masks(PARTS.predict(img, conf=PARTS_CONF, device="cpu", verbose=False)[0], shape)
    damages = to_masks(DAMAGE.predict(img, conf=DAMAGE_CONF, device="cpu", verbose=False)[0], shape)

    findings = []
    for d in damages:
        d_area = d["mask"].sum()
        best_part, best_inter = None, 0
        for p in parts:
            inter = np.logical_and(d["mask"], p["mask"]).sum()
            if inter > best_inter:
                best_part, best_inter = p, inter

        if best_part is not None and d_area and best_inter / d_area >= MIN_OVERLAP:
            part_name = best_part["name"]
            ratio = min(d_area / best_part["mask"].sum(), 1.0)
        else:
            part_name, ratio = "unassigned", None

        findings.append({
            "part": part_name,
            "damage": d["name"],
            "confidence": round(d["conf"], 2),
            "damage_pct_of_part": round(float(ratio) * 100, 1) if ratio else None,
            "severity": severity(d["name"], ratio),
            "_poly": d["poly"],
        })

    annotated = cv2.cvtColor(draw(img, parts, findings), cv2.COLOR_BGR2RGB)
    rows = [[f["part"], f["damage"], f["confidence"],
             f["damage_pct_of_part"] if f["damage_pct_of_part"] is not None else "-",
             f["severity"]] for f in findings]
    return annotated, rows, summarize(findings)


examples = [[str(p)] for p in sorted(Path("examples").glob("*.jpg"))]

demo = gr.Interface(
    fn=assess_image,
    inputs=gr.Image(type="numpy", label="Car photo"),
    outputs=[
        gr.Image(label="Assessment"),
        gr.Dataframe(headers=HEADERS, label="Findings"),
        gr.JSON(label="Summary by part"),
    ],
    examples=examples,
    title="Vehicle Damage Assessment",
    description=(
        "Upload a car photo. Two custom-trained YOLO11 segmentation models detect "
        "**23 car parts** and **6 damage types** (scratch, dent, crack, glass shatter, "
        "lamp broken, tire flat), then match each damage to the part it's on.\n\n"
        "Works best with a wide shot showing the whole car side. Severity is an area-based "
        "heuristic, not a repair-cost estimate."
    ),
    article=(
        "Code: [github.com/Lokeshroy2/vision-ai-lab](https://github.com/Lokeshroy2/vision-ai-lab) · "
        "Damage data: CarDD (CC BY 4.0)"
    ),
)

if __name__ == "__main__":
    demo.launch()