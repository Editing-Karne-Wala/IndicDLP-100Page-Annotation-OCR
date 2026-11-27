"""
Verification tests for the 100-page annotation & Bengali OCR repository:
- Validates the custom Label Studio XML template matches the JSON result schema
- Verifies all 10 plug-and-play JSON batches (100 pages, base64 images, 5,750 boxes, 5,707 OCR)
- Tests Gemini API quota rotation / fallback behavior cleanly with mocks
"""

import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from auto_annotator import CLASS_MAP, EXCLUDE_LABELS, ocr_with_gemini
from verify_batches import verify_batches


class TestAnnotationOCRPipeline(unittest.TestCase):
    def test_xml_config_matches_expected_schema(self):
        xml_path = REPO_ROOT / "configs" / "label_studio_ocr_config.xml"
        tree = ET.parse(xml_path)
        root = tree.getroot()

        img_el = root.find("Image")
        rect_el = root.find("RectangleLabels")
        txt_el = root.find("TextArea")

        self.assertIsNotNone(img_el)
        self.assertEqual(img_el.attrib.get("value"), "$image")
        self.assertEqual(rect_el.attrib.get("name"), "label")
        self.assertEqual(txt_el.attrib.get("name"), "ocr")
        self.assertEqual(txt_el.attrib.get("perRegion"), "true")

        xml_labels = {lbl.attrib["value"] for lbl in rect_el.findall("Label")}
        self.assertEqual(xml_labels, {"Headline", "Subtitle", "BodyText", "Caption", "Image"})
        self.assertTrue(set(CLASS_MAP.values()).issubset(xml_labels))
        self.assertIn("advertisement", EXCLUDE_LABELS)

    def test_all_10_plug_and_play_batches(self):
        batches_dir = REPO_ROOT / "dataset" / "annotated_batches"
        summary = verify_batches(batches_dir, summary_out=None)

        self.assertEqual(summary["total_batches"], 10)
        self.assertEqual(summary["total_pages"], 100)
        self.assertEqual(summary["total_boxes"], 5750)
        self.assertEqual(summary["total_transcribed"], 5707)
        for b in summary["batches"]:
            self.assertEqual(b["embedded_images"], 10)

    def test_gemini_rotation_and_exhaustion_fallback(self):
        # First client hits 429 quota limit; second client succeeds cleanly.
        c1 = MagicMock()
        c1.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
        c2 = MagicMock()
        c2.models.generate_content.return_value = MagicMock(text="বাংলা শিরোনাম")

        clients = [
            {"client": c1, "key_id": "key1...", "last_used": 0.0, "exhausted": False},
            {"client": c2, "key_id": "key2...", "last_used": 0.0, "exhausted": False},
        ]
        crop = Image.new("RGB", (64, 32), color=(255, 255, 255))
        out = ocr_with_gemini(crop, clients, [0])

        self.assertEqual(out, "বাংলা শিরোনাম")
        self.assertTrue(clients[0]["exhausted"])
        self.assertFalse(clients[1]["exhausted"])

        # When every key is exhausted, ocr_with_gemini returns "" so EasyOCR Bangla takes over.
        clients[1]["exhausted"] = True
        self.assertEqual(ocr_with_gemini(crop, clients, [0]), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
