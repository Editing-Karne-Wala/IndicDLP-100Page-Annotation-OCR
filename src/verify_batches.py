"""
Verifies all 10 plug-and-play Label Studio JSON batch files (1.json to 10.json)
for embedded base64 images, XML tag compatibility, bounding box counts, and OCR saturation,
then saves dataset/batch_summary.json.
"""

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ALLOWED_LABELS = {"Headline", "Subtitle", "BodyText", "Caption", "Image"}


def verify_batches(batches_dir: Path, summary_out: Path | None = None) -> dict:
    batch_files = sorted(
        (p for p in batches_dir.glob("*.json") if p.stem.isdigit()),
        key=lambda p: int(p.stem),
    )
    if not batch_files:
        raise FileNotFoundError(f"No numbered batch JSONs (1.json..10.json) found in {batches_dir}")

    summary = {
        "total_batches": len(batch_files),
        "total_pages": 0,
        "total_boxes": 0,
        "total_transcribed": 0,
        "label_counts": {},
        "batches": [],
    }

    for bf in batch_files:
        with open(bf, "r", encoding="utf-8") as f:
            tasks = json.load(f)

        pages = len(tasks)
        boxes = 0
        ocr_done = 0
        embedded_b64_ok = 0

        for task in tasks:
            img_val = task.get("data", {}).get("image", "")
            if img_val.startswith("data:image/jpeg;base64,") or img_val.startswith("data:image/png;base64,"):
                embedded_b64_ok += 1

            results = task.get("annotations", [{}])[0].get("result", [])
            for r in results:
                rtype = r.get("type")
                if rtype == "rectanglelabels":
                    if r.get("from_name") != "label" or r.get("to_name") != "image":
                        raise ValueError(f"{bf.name}: Tag mismatch on rectanglelabels ({r.get('from_name')}/{r.get('to_name')})")
                    boxes += 1
                    for lbl in r.get("value", {}).get("rectanglelabels", []):
                        if lbl not in ALLOWED_LABELS:
                            raise ValueError(f"{bf.name}: Unexpected label '{lbl}'")
                        summary["label_counts"][lbl] = summary["label_counts"].get(lbl, 0) + 1
                elif rtype == "textarea":
                    if r.get("from_name") != "ocr" or r.get("to_name") != "image":
                        raise ValueError(f"{bf.name}: Tag mismatch on textarea ({r.get('from_name')}/{r.get('to_name')})")
                    txt = " ".join(r.get("value", {}).get("text", [])).strip()
                    if txt:
                        ocr_done += 1

        summary["total_pages"] += pages
        summary["total_boxes"] += boxes
        summary["total_transcribed"] += ocr_done
        summary["batches"].append({
            "file": bf.name,
            "size_mb": round(bf.stat().st_size / (1024 * 1024), 2),
            "pages": pages,
            "embedded_images": embedded_b64_ok,
            "boxes": boxes,
            "transcribed": ocr_done,
        })
        print(
            f"{bf.name:8s} | {pages:2d} pages | {embedded_b64_ok:2d} embedded imgs | "
            f"{boxes:4d} boxes | {ocr_done:4d} OCR ({bf.stat().st_size/(1024*1024):.2f} MB)"
        )

    pct = (summary["total_transcribed"] / max(1, summary["total_boxes"])) * 100.0
    print("-" * 72)
    print(f"TOTAL: {summary['total_pages']} pages | {summary['total_boxes']} boxes | {summary['total_transcribed']} OCR ({pct:.2f}%)")
    print("Labels:", summary["label_counts"])

    if summary_out:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved summary -> {summary_out}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate cleaned 100-page plug-and-play Label Studio JSON batches.")
    parser.add_argument("--batches-dir", type=str, default=str(REPO_ROOT / "dataset" / "annotated_batches"))
    parser.add_argument("--summary-out", type=str, default=str(REPO_ROOT / "dataset" / "batch_summary.json"))
    args = parser.parse_args()

    verify_batches(Path(args.batches_dir), Path(args.summary_out))
