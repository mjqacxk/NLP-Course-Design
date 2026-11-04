"""Local, page-preserving extraction. No OCR or vision text is fabricated."""
import hashlib
import json
import re
import threading
from pathlib import Path

import pymupdf
from pptx import Presentation

_ocr_engine = None
_ocr_lock = threading.Lock()


def ocr_page(page):
    global _ocr_engine
    import numpy as np
    from rapidocr_onnxruntime import RapidOCR
    with _ocr_lock:
        if _ocr_engine is None:
            _ocr_engine = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=4)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25), alpha=False)
        image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        result, _ = _ocr_engine(image[:, :, ::-1].copy())
    result = result or []
    boxes = [{"bbox": box, "text": text, "confidence": float(score)} for box, text, score in result]
    return clean("\n".join(item["text"] for item in boxes)), boxes


def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean(text):
    return re.sub(r"[ \t]+", " ", text.replace("\x00", "")).strip()


def title_from(text, fallback):
    lines = [clean(line) for line in text.splitlines() if len(clean(line)) > 2]
    lines = [x for x in lines if not re.fullmatch(r"\d+|.*@.*|https?://.*", x)]
    return lines[0][:140] if lines else fallback


def parse(path: Path, cache_dir=None):
    if path.suffix.lower() == ".pdf":
        return parse_pdf(path, cache_dir)
    if path.suffix.lower() == ".pptx":
        return parse_pptx(path)
    raise ValueError("仅支持 PDF 和 PPTX")


def parse_pdf(path, cache_dir=None):
    pages = []
    cache = {}
    cache_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / (digest(path) + "-rapidocr123-scale125.jsonl")
        if cache_path.exists():
            for line in cache_path.read_text("utf-8").splitlines():
                try:
                    item = json.loads(line)
                    printed = re.findall(r"Page\s*(\d+)", item["text"], re.IGNORECASE)
                    item.setdefault("printed_slide_number", int(printed[-1]) if printed else None)
                    item.setdefault("ocr_render_scale", 1.25 if item.get("extraction_method") == "ocr" else None)
                    cache[item["page"]] = item
                except json.JSONDecodeError:
                    # Ignore only an incomplete final checkpoint after interruption.
                    continue
    with pymupdf.open(path) as pdf:
        if pdf.is_encrypted:
            raise ValueError("加密课件需要先提供可读取副本")
        for i, page in enumerate(pdf):
            if i + 1 in cache:
                pages.append(cache[i + 1])
                continue
            text = clean(page.get_text(sort=True))
            native_chars = len(text)
            images = len(page.get_images())
            # Geometry is retained; math semantics require manual verification.
            blocks = [{"bbox": list(b[:4]), "text": clean(b[4])}
                      for b in page.get_text("blocks") if b[6] == 0]
            method, ocr_boxes = "native", []
            if len(text) < 40 and images > 0:
                text, ocr_boxes = ocr_page(page)
                method = "ocr"
            pages.append({"page": i + 1, "title": title_from(text, path.stem),
                          "text": text, "blocks": blocks, "images": images,
                          "extraction_method": method, "native_characters": native_chars,
                          "printed_slide_number": int(re.findall(r"Page\s*(\d+)", text, re.IGNORECASE)[-1]) if re.findall(r"Page\s*(\d+)", text, re.IGNORECASE) else None,
                          "ocr_render_scale": 1.25 if method == "ocr" else None,
                          "ocr_boxes": ocr_boxes,
                          "ocr_confidence_mean": sum(b["confidence"] for b in ocr_boxes) / len(ocr_boxes) if ocr_boxes else None,
                          "drawing_count": len(page.get_drawings()),
                          "formula_markers": len(re.findall(r"[∑∏∫∈∇θαβσλℒ]|[=≈]", text)),
                          "replacement_chars": text.count("�"),
                          "needs_review": len(text) < 40 or "�" in text or any(b["confidence"] < .7 for b in ocr_boxes),
                          "possible_scan": native_chars < 40 and images > 0,
                          "tables": [], "table_detection": "not_run",
                          "generated_caption": False})
            if cache_path:
                with cache_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(pages[-1], ensure_ascii=False) + "\n")
            if method == "ocr" and (i + 1) % 10 == 0:
                print(f"  OCR {path.name}: {i+1}/{len(pdf)}", flush=True)
    return pages


def parse_pptx(path):
    presentation = Presentation(path)
    pages = []
    for i, slide in enumerate(presentation.slides):
        texts, tables = [], []

        def walk(shapes):
            for shape in shapes:
                if shape.shape_type == 6:
                    walk(shape.shapes)
                if shape.has_text_frame:
                    texts.append(shape.text)
                if shape.has_table:
                    rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                    tables.append(rows)
                    texts.extend(" | ".join(row) for row in rows)
        walk(slide.shapes)
        text = clean("\n".join(texts))
        title = slide.shapes.title.text if slide.shapes.title else title_from(text, path.stem)
        pages.append({"page": i + 1, "title": title, "text": text, "tables": tables,
                      "images": sum(s.shape_type == 13 for s in slide.shapes),
                      "needs_review": len(text) < 40, "generated_caption": False})
    return pages


def tokenize(text):
    """Local lexical search only. This is NOT a semantic embedding."""
    text = text.lower()
    words = re.findall(r"[a-z][a-z0-9_-]+", text)
    for sequence in re.findall(r"[\u4e00-\u9fff]+", text):
        words.extend(sequence[i:i + 2] for i in range(max(1, len(sequence) - 1)))
    return words

