"""
Broadsheet layout pre-annotator and Bengali OCR pipeline for Label Studio.

Takes a batch of 10 newspaper scans, runs YOLOv10x to detect layout regions,
transcribes Bengali text via rate-paced Gemini API keys (rotating across accounts
and switching to EasyOCR Bangla whenever keys run out), and embeds each scan as
base64 inside a single plug-and-play .json ready to drag-and-drop into Label Studio.
"""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
import cv2
import easyocr
from PIL import Image
import torch
from ultralytics import YOLO

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

# Map IndicDLP's 42 classes down to the 5 labels in our Label Studio XML template.
CLASS_MAP = {
    "headline": "Headline",
    "title": "Headline",
    "header": "Headline",
    "flag": "Headline",
    "sub-title": "Subtitle",
    "sub-headline": "Subtitle",
    "heading": "Subtitle",
    "section-title": "Subtitle",
    "sub-section-title": "Subtitle",
    "paragraph": "BodyText",
    "ordered-list": "BodyText",
    "unordered-list": "BodyText",
    "table": "BodyText",
    "table-of-contents": "BodyText",
    "index": "BodyText",
    "sidebar": "BodyText",
    "caption": "Caption",
    "table-caption": "Caption",
    "figure-caption": "Caption",
    "figure": "Image",
}

# Explicit ads flagged by YOLO get skipped up front; the rest still need manual review in Label Studio.
EXCLUDE_LABELS = {"advertisement", "ad"}


def resolve_weights_path(weights_name: str = "md2_PT_indicdlp_FT.pt") -> Path:
    """Locate YOLOv10x IndicDLP weights via env var, local weights/, or sibling repo."""
    candidates = []
    if os.environ.get("INDICDLP_WEIGHTS_DIR"):
        candidates.append(Path(os.environ["INDICDLP_WEIGHTS_DIR"]) / weights_name)
    candidates.extend([
        REPO_ROOT / "weights" / weights_name,
        SRC_DIR / weights_name,
        REPO_ROOT.parent / "IndicDLP-Live-Layout-Studio" / "weights" / weights_name,
    ])
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Missing YOLO weights '{weights_name}'. Download with:\n"
        f'  curl -L "https://zenodo.org/records/15881917/files/{weights_name}?download=1" -o weights/{weights_name}'
    )


def init_gemini_clients() -> list[dict]:
    """
    Build a pool of Gemini clients from comma-separated GEMINI_API_KEYS.
    Note: keys must come from different Google Cloud / AI Studio accounts because free-tier
    15 RPM / daily quotas are enforced per project/account, not per key string.
    """
    raw_keys = [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",") if k.strip()]
    single_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if single_key and single_key not in raw_keys:
        raw_keys.append(single_key)

    clients = []
    if not raw_keys:
        return clients

    try:
        from google import genai
        from google.genai import types

        for key in raw_keys:
            c = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=15000))
            clients.append({"client": c, "key_id": key[:8] + "...", "last_used": 0.0, "exhausted": False})
        print(f"Initialized {len(clients)} Gemini API client(s).", flush=True)
    except Exception as exc:
        print(f"Could not initialize Google GenAI SDK ({exc}). Using EasyOCR Bangla instead.", flush=True)
    return clients


def ocr_with_gemini(crop_img: Image.Image, clients: list[dict], key_idx_ref: list[int]) -> str:
    """
    Transcribe a cropped region with Gemini while spacing requests (>=4.1s per client)
    so we stay under the 15 RPM cap. Rotates across accounts on 429/quota exhaustion.
    """
    active = [c for c in clients if not c["exhausted"]]
    if not active:
        return ""

    prompt = (
        "Transcribe the Bengali text in this historical newspaper snippet verbatim. "
        "Output only the exact transcribed Bengali text without preamble or commentary:"
    )

    for _ in range(len(clients) * 2):
        idx = key_idx_ref[0] % len(clients)
        key_idx_ref[0] = (idx + 1) % len(clients)
        entry = clients[idx]
        if entry["exhausted"]:
            continue

        # Enforce at least 4.1s between requests on the same project/account.
        elapsed = time.time() - entry["last_used"]
        if elapsed < 4.1:
            time.sleep(4.1 - elapsed)

        try:
            entry["last_used"] = time.time()
            response = entry["client"].models.generate_content(
                model="gemini-2.5-flash",
                contents=[crop_img, prompt],
            )
            if response and response.text:
                lines = [
                    ln
                    for ln in response.text.strip().split("\n")
                    if not ln.lower().startswith("here is") and not ln.lower().startswith("transcription:")
                ]
                return "\n".join(lines).strip()
        except Exception as exc:
            err = str(exc)
            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                # Mark exhausted if daily quota or repeated 429 hits so we switch key or fall back to EasyOCR.
                print(f"Key [{entry['key_id']}] hit quota/429, switching to next account key or EasyOCR...", flush=True)
                entry["exhausted"] = True
            elif "503" in err or "504" in err:
                time.sleep(1.5)
            else:
                time.sleep(0.5)

    return ""


def ocr_with_easyocr(reader: easyocr.Reader, crop_bgr) -> str:
    """Local EasyOCR Bangla fallback when Gemini keys are missing or exhausted."""
    try:
        results = reader.readtext(crop_bgr)
        lines = [r[1].strip() for r in results if len(r[1].strip()) > 0]
        return "\n".join(lines).strip()
    except Exception:
        return ""


def run_batch_annotation(input_dir: Path, output_json: Path, max_pages: int = 10):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_gpu_ocr = torch.cuda.is_available()

    weights_path = resolve_weights_path()
    print(f"Device: {device} | Loading YOLO layout weights from {weights_path}", flush=True)
    yolo_model = YOLO(str(weights_path))
    reader = easyocr.Reader(["bn"], gpu=use_gpu_ocr, verbose=False)
    gemini_clients = init_gemini_clients()
    key_idx_ref = [0]

    valid_exts = {".jpg", ".jpeg", ".png"}
    image_files = sorted(f for f in input_dir.iterdir() if f.suffix.lower() in valid_exts)[:max_pages]
    if not image_files:
        raise FileNotFoundError(f"No scan images found in {input_dir}")

    print(f"Found {len(image_files)} scans in {input_dir} (keeping batch <= {max_pages} so Label Studio stays stable).", flush=True)
    tasks = []

    for idx, img_path in enumerate(image_files, 1):
        t0 = time.time()
        print(f"[{idx:02d}/{len(image_files):02d}] Processing {img_path.name}...", flush=True)

        with Image.open(img_path) as pil_img:
            pil_rgb = pil_img.convert("RGB")
            w_orig, h_orig = pil_rgb.size

        with open(img_path, "rb") as raw_f:
            b64_data = base64.b64encode(raw_f.read()).decode("utf-8")
        mime = "png" if img_path.suffix.lower() == ".png" else "jpeg"
        data_uri = f"data:image/{mime};base64,{b64_data}"

        cv_img = cv2.imread(str(img_path))
        res = list(
            yolo_model.predict(
                source=str(img_path),
                conf=0.22,
                iou=0.45,
                imgsz=1024,
                device=0 if device.startswith("cuda") else "cpu",
                verbose=False,
            )
        )[0]

        ls_results = []
        region_count = 0

        if res.boxes is not None and len(res.boxes) > 0:
            names = yolo_model.names
            for r_idx, ((x1, y1, x2, y2), _, k) in enumerate(
                zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())
            ):
                orig_lbl = names[int(k)].lower()
                if orig_lbl in EXCLUDE_LABELS:
                    continue

                rx = round(float(x1) / w_orig * 100.0, 4)
                ry = round(float(y1) / h_orig * 100.0, 4)
                rw = round(float(x2 - x1) / w_orig * 100.0, 4)
                rh = round(float(y2 - y1) / h_orig * 100.0, 4)

                # Skip the narrow date/title banner strip at the top of pages (y < 5.5% and tiny height).
                if ry < 5.5 and rh < 3.0:
                    continue

                std_label = CLASS_MAP.get(orig_lbl, "BodyText")
                reg_id = f"scan_{idx}_reg_{r_idx}"
                region_count += 1

                ls_results.append({
                    "original_width": w_orig,
                    "original_height": h_orig,
                    "image_rotation": 0,
                    "value": {
                        "x": rx,
                        "y": ry,
                        "width": rw,
                        "height": rh,
                        "rotation": 0,
                        "rectanglelabels": [std_label],
                    },
                    "id": reg_id,
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "origin": "manual",
                })

                if std_label != "Image":
                    bx1, by1 = max(0, int(x1)), max(0, int(y1))
                    bx2, by2 = min(w_orig, int(x2)), min(h_orig, int(y2))
                    crop_pil = pil_rgb.crop((bx1, by1, bx2, by2))

                    ocr_text = ocr_with_gemini(crop_pil, gemini_clients, key_idx_ref) if gemini_clients else ""
                    if not ocr_text and cv_img is not None:
                        crop_cv = cv_img[by1:by2, bx1:bx2]
                        if crop_cv is not None and crop_cv.size > 0:
                            ocr_text = ocr_with_easyocr(reader, crop_cv)

                    if not ocr_text:
                        ocr_text = f"[{std_label}]"

                    ls_results.append({
                        "original_width": w_orig,
                        "original_height": h_orig,
                        "image_rotation": 0,
                        "value": {
                            "x": rx,
                            "y": ry,
                            "width": rw,
                            "height": rh,
                            "rotation": 0,
                            "text": [ocr_text],
                        },
                        "id": reg_id,
                        "from_name": "ocr",
                        "to_name": "image",
                        "type": "textarea",
                        "origin": "manual",
                    })

        tasks.append({
            "data": {
                "image": data_uri,
                "filename": img_path.name,
                "page_number": idx,
            },
            "annotations": [{"result": ls_results}],
        })
        print(f"  Done {region_count} regions in {time.time() - t0:.2f}s", flush=True)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as out_f:
        json.dump(tasks, out_f, ensure_ascii=False, indent=2)

    print(f"\nSaved {len(tasks)} plug-and-play Label Studio tasks -> {output_json}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-annotate 10 broadsheet scans into a plug-and-play Label Studio JSON.")
    parser.add_argument("--input-dir", type=str, default=str(REPO_ROOT / "dataset" / "sample_scans"))
    parser.add_argument("--output-json", type=str, default=str(REPO_ROOT / "dataset" / "sample_preannotated_batch.json"))
    parser.add_argument("--max-pages", type=int, default=10, help="Keep <= 10 scans per JSON so Label Studio doesn't lag or crash.")
    args = parser.parse_args()

    run_batch_annotation(Path(args.input_dir), Path(args.output_json), max_pages=args.max_pages)
