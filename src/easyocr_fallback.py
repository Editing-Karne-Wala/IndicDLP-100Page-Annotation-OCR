"""
Local EasyOCR Bengali fallback filler.
Scans an existing Label Studio JSON and fills any empty/missing non-Image `ocr`
regions locally on GPU or CPU, decoding base64 images directly if no folder is given.
"""

import argparse
import base64
import io
import json
import time
from pathlib import Path
import easyocr
import numpy as np
from PIL import Image
import torch


def load_task_image(task: dict, scans_dir: Path | None) -> Image.Image | None:
    """Load task image either from its embedded base64 URI or from scans_dir."""
    img_val = task.get("data", {}).get("image", "")
    if img_val.startswith("data:image") and "," in img_val:
        raw_b64 = img_val.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")

    fname = task.get("data", {}).get("filename", "")
    if scans_dir and fname:
        fpath = scans_dir / fname
        if fpath.exists():
            return Image.open(fpath).convert("RGB")
    return None


def fill_missing_ocr(json_path: Path, scans_dir: Path | None = None, output_path: Path | None = None):
    use_gpu = torch.cuda.is_available()
    print(f"Initializing EasyOCR Bangla (GPU={use_gpu})...", flush=True)
    reader = easyocr.Reader(["bn"], gpu=use_gpu, verbose=False)

    with open(json_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    total_filled = 0
    for idx, task in enumerate(tasks, 1):
        res_list = task.get("annotations", [{}])[0].get("result", [])
        existing_texts = {
            r["id"]: r["value"]["text"][0]
            for r in res_list
            if r.get("type") == "textarea" and r.get("value", {}).get("text")
        }

        missing = [
            r
            for r in res_list
            if r.get("type") == "rectanglelabels"
            and r["value"]["rectanglelabels"][0] != "Image"
            and (r["id"] not in existing_texts or not str(existing_texts[r["id"]]).strip())
        ]

        if not missing:
            print(f"[{idx:02d}/{len(tasks):02d}] No missing OCR regions.", flush=True)
            continue

        orig_img = load_task_image(task, scans_dir)
        if orig_img is None:
            print(f"[{idx:02d}/{len(tasks):02d}] Could not locate image data, skipping.", flush=True)
            continue

        w_orig, h_orig = orig_img.size
        orig_np = np.array(orig_img)
        t0 = time.time()
        new_items = []

        for rect in missing:
            val = rect["value"]
            x1 = max(0, int(round(val["x"] * w_orig / 100.0)))
            y1 = max(0, int(round(val["y"] * h_orig / 100.0)))
            bw = max(10, int(round(val["width"] * w_orig / 100.0)))
            bh = max(10, int(round(val["height"] * h_orig / 100.0)))
            crop_np = orig_np[y1 : min(h_orig, y1 + bh), x1 : min(w_orig, x1 + bw)]

            try:
                txt = " ".join(reader.readtext(crop_np, detail=0)).strip()
            except Exception:
                txt = ""

            if not txt:
                txt = f"[{val['rectanglelabels'][0]}]"

            new_items.append({
                "original_width": w_orig,
                "original_height": h_orig,
                "image_rotation": 0,
                "value": {
                    "x": val["x"],
                    "y": val["y"],
                    "width": val["width"],
                    "height": val["height"],
                    "rotation": 0,
                    "text": [txt],
                },
                "id": rect["id"],
                "from_name": "ocr",
                "to_name": "image",
                "type": "textarea",
                "origin": "manual",
            })

        task["annotations"][0]["result"].extend(new_items)
        total_filled += len(new_items)
        print(f"[{idx:02d}/{len(tasks):02d}] Filled {len(new_items)} missing OCR boxes in {time.time() - t0:.1f}s", flush=True)

    target = output_path or json_path
    with open(target, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False)
    print(f"Done. Filled {total_filled} regions -> {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill missing OCR annotations using local EasyOCR Bangla.")
    parser.add_argument("--json-path", type=str, required=True, help="Label Studio JSON file to backfill.")
    parser.add_argument("--scans-dir", type=str, default=None, help="Optional folder of JPEGs if not embedded as base64.")
    parser.add_argument("--output-path", type=str, default=None, help="Output JSON (defaults to updating --json-path).")
    args = parser.parse_args()

    scans = Path(args.scans_dir) if args.scans_dir else None
    out = Path(args.output_path) if args.output_path else None
    fill_missing_ocr(Path(args.json_path), scans_dir=scans, output_path=out)
