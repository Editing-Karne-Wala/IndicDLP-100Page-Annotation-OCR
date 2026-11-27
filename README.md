# IndicDLP: 100-Page Bengali Broadsheet Annotation & OCR Pipeline

Automated layout annotation (YOLOv10x) + Bengali OCR transcription pipeline for historical 1946 *Jugantar* newspaper broadsheets, packaged with all 10 verified plug-and-play Label Studio batch files (`1.json` through `10.json`, 100 pages total).

---

## What Is Plug-and-Play `.json` (and Why Are There 10 Separate Files)?

### How the Plug-and-Play `.json` Works on IndicDLP / Label Studio
Normally, exporting Label Studio tasks only saves plain image filenames like `"image": "1946-01-01_page_001.jpg"`, which breaks immediately in Label Studio with `"There was an issue loading URL from $image value"` unless every teammate manually configures a local HTTP image server and CORS headers.

Instead, every `.json` file under `dataset/annotated_batches/` (`1.json` to `10.json`) is a **self-contained, plug-and-play file**:
1. Each task embeds the full JPEG broadsheet directly as a Base64 data URI (`"data": {"image": "data:image/jpeg;base64,..."}`).
2. All manually verified bounding boxes (`from_name: "label"`) and pre-filled Bengali OCR transcriptions (`from_name: "ocr"`) are stored right inside each task's `annotations[0].result`.
3. Once you paste the XML config below into your Label Studio project on IndicDLP, dragging and dropping any `.json` loads all 10 newspaper scans, boxes, and Bengali OCR text immediately with zero external image server setup.

### Why 10 Separate `.json` Files Instead of One Huge 100-Page File?
Each base64-embedded high-resolution broadsheet JPEG (`1714 x 2420`) is ~1.6 MB. Putting all 100 pages into a single JSON makes one ~165 MB import payload that clogs Label Studio's browser parser, stalls SQLite/Django uploads, and triggers runtime timeout errors during import (we hit this exact crash when trying single 100-image JSON imports). Splitting the 100 scans into **10 batches of 10 pages (`1.json`–`10.json`, ~15–17 MB each)** keeps every upload fast, responsive, and crash-free.

---

## Custom Label Studio XML Template (Required Setup)

In Label Studio / IndicDLP Live Layout Studio:
1. Create a new Project (e.g., `Jugantar_Batch_01`).
2. Go to **Settings -> Labeling Interface -> Code**.
3. Paste the exact XML template (also saved at [configs/label_studio_ocr_config.xml](configs/label_studio_ocr_config.xml)) and click **Save**:

```xml
<View>
  <Image name="image" value="$image" zoom="true" zoomBy="1.5" rotateControl="true"/>

  <RectangleLabels name="label" toName="image">
    <Label value="Headline" background="#FF4D4F" hotkey="1"/>
    <Label value="Subtitle" background="#FFA940" hotkey="2"/>
    <Label value="BodyText" background="#1890FF" hotkey="3"/>
    <Label value="Caption" background="#52C41A" hotkey="4"/>
    <Label value="Image" background="#722ED1" hotkey="5"/>
  </RectangleLabels>

  <TextArea name="ocr" toName="image" editable="true" perRegion="true" rows="5" displayMode="region-list"/>
</View>
```

4. Click **Import**, drag and drop one of `dataset/annotated_batches/1.json` .. `10.json`, and start reviewing.

---

## Installation & Running the Auto-Annotator Pipeline

### 1. Environment & Hardware Auto-Detection
`src/auto_annotator.py` automatically checks `torch.cuda.is_available()`—using CUDA on NVIDIA GPUs and safely falling back to multi-threaded CPU mode on Intel/AMD laptops:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# Or CPU-only: pip install torch torchvision
pip install -r requirements.txt
```

Download the IndicDLP YOLOv10x layout detector weights (`md2_PT_indicdlp_FT.pt`):

```bash
mkdir weights
curl -L -C - -o weights/md2_PT_indicdlp_FT.pt "https://zenodo.org/records/15881917/files/md2_PT_indicdlp_FT.pt?download=1"
```

### 2. Gemini API Keys & Automatic EasyOCR Bangla Fallback
Our pipeline runs **Gemini (`gemini-2.5-flash`)** for high-accuracy historical Bengali OCR, but free-tier Gemini keys enforce a strict **15 RPM / daily quota per Google Cloud project/account** (`429 RESOURCE_EXHAUSTED`):
* If you supply comma-separated keys from **different Google accounts** via `GEMINI_API_KEYS`, `src/auto_annotator.py` enforces a `4.1s` spacing per key and rotates cleanly across accounts:
  ```bash
  set GEMINI_API_KEYS=AIzaSy_Account1,AIzaSy_Account2
  python src/auto_annotator.py --input-dir dataset/sample_scans --output-json out_batch1.json
  ```
* Whenever an API key hits quota exhaustion—or when **all API keys are exhausted** (or omitted)—`src/auto_annotator.py` automatically switches over to **local EasyOCR Bangla (`easyocr.Reader(['bn'])`)** so zero non-image bounding boxes are ever left un-transcribed.
* If an existing JSON batch has empty OCR slots, backfill it locally on GPU/CPU with:
  ```bash
  python src/easyocr_fallback.py --json-path dataset/annotated_batches/1.json
  ```

---

## Repository Directory Map (and Original Working Paths)

| Clean Directory Here | Contents | Original Path During Work |
| :--- | :--- | :--- |
| `src/` | `auto_annotator.py`, `easyocr_fallback.py`, `verify_batches.py`, `build_notebook.py` | `IndicDLP-Live-Layout-Studio\annotator_standalone.py`, `run_gpu_easyocr_fallback.py` |
| `configs/` | Custom Label Studio 5-class OCR XML template | `IndicDLP-Live-Layout-Studio\configs\label_studio_ocr_config.xml` |
| `dataset/annotated_batches/` | Final 10 cleaned plug-and-play JSONs (`1.json`–`10.json`, 100 pages) | `C:\Users\shiny\Desktop\Newspaper_Batches_LabelStudio\New_Ones\{1..10}.json` |
| `dataset/sample_scans/` | 10 sample broadsheet `.jpg` scans (`test_1`) for testing scripts | `C:\Users\shiny\Downloads\Newspaper_Scans\Extracted\test_1\` |
| `dataset/interns.xlsx` | Source spreadsheet with all Google Drive links forwarded on Discord | `C:\Users\shiny\Documents\interns.xlsx` |
| `notebooks/` | Executed notebook plotting batch stats, labels, and a decoded page | *(generated in this repo)* |
| `tests/` | Unit & schema tests (`python -m unittest tests/test_annotator_pipeline.py -v`) | *(added in this repo)* |

---

## Important Note on Manual Verification & Advertisement Removal

Running YOLOv10x + OCR automatically gave us **8,258 bounding boxes** and **8,206 transcriptions** across the initial 100 pages, which saved huge amounts of manual box drawing. **However, after the automated YOLO pass finished, we still had to open every single page manually inside Label Studio to inspect the predictions and strip out advertisement bounding boxes** (and fix occasional stray layouts), leaving the final clean editorial dataset of **5,750 verified boxes** and **5,707 Bengali transcriptions** (**99.25%** OCR coverage across all 100 pages) stored in `dataset/annotated_batches/`.
