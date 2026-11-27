"""
Builds notebooks/annotation_ocr_overview.ipynb to chart batch counts,
label breakdown, manual ad-removal impact, and a sample page decoded
directly from a plug-and-play Label Studio JSON.
"""

import json
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "annotation_ocr_overview.ipynb"


def build_notebook():
    cells = []

    def md(text):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().split("\n")],
        })

    def code(text):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in text.strip().split("\n")],
        })

    md(
        "# IndicDLP 100-Page Annotation & Bengali OCR Summary\n"
        "Verification charts and sample visualization across all 10 plug-and-play Label Studio batches "
        "(`dataset/annotated_batches/1.json` through `10.json`)."
    )

    code(
        "import base64\n"
        "import io\n"
        "import json\n"
        "from pathlib import Path\n"
        "import cv2\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "from PIL import Image\n\n"
        "plt.rcParams['figure.dpi'] = 120\n"
        "REPO_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "with open(REPO_ROOT / 'dataset' / 'batch_summary.json', 'r', encoding='utf-8') as f:\n"
        "    summary = json.load(f)\n"
        "print(f\"Loaded summary: {summary['total_pages']} pages | {summary['total_boxes']} boxes | {summary['total_transcribed']} OCR\")"
    )

    md("## 1. Per-Batch Boxes & OCR Saturation + Label Distribution + Manual Ad Cleanup")

    code(
        "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n\n"
        "files = [b['file'] for b in summary['batches']]\n"
        "boxes = [b['boxes'] for b in summary['batches']]\n"
        "ocrs = [b['transcribed'] for b in summary['batches']]\n"
        "x = np.arange(len(files))\n"
        "axes[0].bar(x - 0.18, boxes, 0.36, label='Bounding Boxes', color='#1890FF', edgecolor='black')\n"
        "axes[0].bar(x + 0.18, ocrs, 0.36, label='Transcribed (OCR)', color='#52C41A', edgecolor='black')\n"
        "axes[0].set_title('100-Page Cleaned Batches (5,750 Boxes / 5,707 OCR)', fontweight='bold', fontsize=11)\n"
        "axes[0].set_xticks(x)\n"
        "axes[0].set_xticklabels(files, rotation=30, ha='right')\n"
        "axes[0].set_ylabel('Count')\n"
        "axes[0].legend()\n\n"
        "lbls = list(summary['label_counts'].keys())\n"
        "lvals = list(summary['label_counts'].values())\n"
        "colors = ['#1890FF', '#FF4D4F', '#FFA940', '#722ED1', '#52C41A']\n"
        "bars = axes[1].bar(lbls, lvals, color=colors[:len(lbls)], edgecolor='black')\n"
        "axes[1].set_title('5-Class Editorial Label Breakdown', fontweight='bold', fontsize=11)\n"
        "axes[1].set_ylabel('Bounding Boxes')\n"
        "for b in bars:\n"
        "    h = b.get_height()\n"
        "    axes[1].annotate(f'{int(h)}', xy=(b.get_x() + b.get_width()/2, h), xytext=(0, 3), textcoords='offset points', ha='center', fontweight='bold')\n\n"
        "stage_bars = axes[2].bar(['Raw YOLO + OCR\\n(Before Cleanup)', 'Manual Verified\\n(Ads Removed)'], [8258, summary['total_boxes']], color=['#FA8C16', '#2ECC71'], width=0.5, edgecolor='black')\n"
        "axes[2].set_title('Manual Ad-Removal Pass in Label Studio', fontweight='bold', fontsize=11)\n"
        "axes[2].set_ylabel('Total Bounding Boxes')\n"
        "axes[2].set_ylim(0, 9500)\n"
        "for b in stage_bars:\n"
        "    h = b.get_height()\n"
        "    axes[2].annotate(f'{int(h)} boxes', xy=(b.get_x() + b.get_width()/2, h), xytext=(0, 4), textcoords='offset points', ha='center', fontweight='bold')\n\n"
        "plt.tight_layout()\n"
        "plt.show()"
    )

    md("## 2. Decoding & Visualizing a Plug-and-Play Task From `dataset/annotated_batches/1.json`")

    code(
        "with open(REPO_ROOT / 'dataset' / 'annotated_batches' / '1.json', 'r', encoding='utf-8') as f:\n"
        "    batch1 = json.load(f)\n\n"
        "task = batch1[0]\n"
        "b64_str = task['data']['image'].split(',', 1)[1]\n"
        "img = Image.open(io.BytesIO(base64.b64decode(b64_str))).convert('RGB')\n"
        "w, h = img.size\n"
        "canvas = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)\n\n"
        "color_map = {'Headline': (79, 77, 255), 'Subtitle': (64, 169, 255), 'BodyText': (255, 144, 24), 'Caption': (26, 196, 82), 'Image': (209, 46, 114)}\n"
        "for r in task['annotations'][0]['result']:\n"
        "    if r['type'] == 'rectanglelabels':\n"
        "        v = r['value']\n"
        "        lbl = v['rectanglelabels'][0]\n"
        "        x1, y1 = int(v['x'] * w / 100), int(v['y'] * h / 100)\n"
        "        x2, y2 = int((v['x'] + v['width']) * w / 100), int((v['y'] + v['height']) * h / 100)\n"
        "        cv2.rectangle(canvas, (x1, y1), (x2, y2), color_map.get(lbl, (200, 200, 200)), 3)\n\n"
        "plt.figure(figsize=(12, 16))\n"
        "plt.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))\n"
        "plt.title(f\"Decoded Plug-and-Play Page: {task['data'].get('filename', 'page_001')} (Ads Manually Removed)\", fontweight='bold')\n"
        "plt.axis('off')\n"
        "plt.tight_layout()\n"
        "plt.show()"
    )

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cells": cells,
                "metadata": {
                    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python", "version": "3.12"},
                },
                "nbformat": 4,
                "nbformat_minor": 4,
            },
            f,
            indent=2,
        )
    print(f"Wrote notebook -> {NOTEBOOK_PATH}")


if __name__ == "__main__":
    build_notebook()
