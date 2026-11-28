"""Convert a mathematics-heavy PDF into auditable Markdown for RAGU.

The default engine is a local Ollama vision model. It reads rendered page
images instead of trusting broken PDF font mappings, which is important for
scanned mathematical books. The model is asked to return Russian prose,
LaTeX formulas, and descriptions of visible figures as structured JSON.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests


DEFAULT_MODEL = "qwen3-vl:8b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
PAGE_MARKER = "<!-- source-pdf-page: {page} -->"
REPLACEMENT_CHARACTER = "\ufffd"

OLLAMA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["markdown", "figures", "warnings"],
    "properties": {
        "markdown": {"type": "string"},
        "figures": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["caption", "description", "bbox", "confidence"],
                "properties": {
                    "caption": {"type": "string"},
                    "description": {"type": "string"},
                    "bbox": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "confidence": {"type": "number"},
                },
            },
        },
        "warnings": {"type": "array", "items": {"type": "string"}},
    },
}

OLLAMA_PROMPT = r"""
Ты выполняешь точную транскрипцию страницы русской математической книги.
Это НЕ задача пересказа. Перепиши весь читаемый текст в том же порядке.

Строгие правила:
1. Отвечай только JSON по заданной схеме.
2. Обычный текст пиши по-русски в Markdown.
3. Все математические формулы переписывай в LaTeX:
   - короткие формулы как \(x_i\), \(x^1\), \(f(x)\), \(x \to y\);
   - отдельные формулы как $$ ... $$;
   - греческие буквы только LaTeX-командами: \alpha, \beta, \lambda;
   - не используй символы Unicode из повреждённого PDF для математики.
4. Не заменяй скобки, стрелки и знаки равенства нечитаемыми символами.
   Используй обычные ASCII/LaTeX варианты: (), ->, =, \le, \ge.
5. Сохраняй номера формул, теорем, примеров, алгоритмов и рисунков.
6. Заголовки оформляй Markdown-заголовками только если они действительно
   видны на странице.
7. Для каждого видимого графика, схемы или иллюстрации создай элемент
   figures. В description опиши только то, что видно: оси, подписи,
   кривые, точки, области, стрелки и смысл подписи. Не выдумывай значения.
   bbox указывай как нормированные координаты [left, top, right, bottom]
   от 0.0 до 1.0 относительно изображения страницы.
   Если часть рисунка неразборчива, прямо укажи это.
8. В поле markdown не вставляй описание рисунка отдельным выдуманным текстом:
   программа добавит его из figures.
9. Если формула или слово неразборчивы, напиши [НЕРАЗБОРЧИВО], а не символ �.
"""


@dataclass(slots=True)
class FigureResult:
    """A figure detected by the vision model."""

    page: int
    caption: str
    description: str
    bbox: list[float]
    confidence: float
    image_path: str | None


@dataclass(slots=True)
class PageResult:
    """Processing metadata for one page."""

    page: int
    source: str
    text_path: str
    image_path: str
    raw_response_path: str
    character_count: int
    figure_count: int
    warnings: list[str]
    needs_review: bool


def _command_or_error(command: str) -> str:
    path = shutil.which(command)
    if path is None:
        raise RuntimeError(
            f"Required command '{command}' was not found. "
            "Install Poppler (pdfinfo and pdftoppm)."
        )
    return path


def _run(command: list[str]) -> str:
    completed = subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed.stdout


def _pdf_page_count(pdf_path: Path) -> int:
    output = _run([_command_or_error("pdfinfo"), str(pdf_path)])
    match = re.search(r"^Pages:\s+(\d+)$", output, re.MULTILINE)
    if match is None:
        raise RuntimeError("pdfinfo did not report a page count")
    return int(match.group(1))


def _render_page(pdf_path: Path, page: int, output_dir: Path, dpi: int) -> Path:
    prefix = output_dir / f"page-{page:04d}"
    expected = prefix.with_suffix(".png")
    if not expected.exists():
        _run([
            _command_or_error("pdftoppm"),
            "-f",
            str(page),
            "-l",
            str(page),
            "-r",
            str(dpi),
            "-png",
            "-singlefile",
            str(pdf_path),
            str(prefix),
        ])
    return expected


def _ollama_image(image_path: Path, max_side: int) -> str:
    """Resize a page in memory to keep the vision prompt within VRAM limits."""
    try:
        from PIL import Image
        from io import BytesIO
    except ImportError as exc:
        raise RuntimeError("Ollama mode requires Pillow; install requirements.txt") from exc

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=92)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _strip_code_fence(value: str) -> str:
    value = value.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    return value.strip()


def _safe_text(value: str) -> str:
    value = value.replace(REPLACEMENT_CHARACTER, "[НЕРАЗБОРЧИВО]")
    value = "".join(
        char if char in "\n\t" or ord(char) >= 32 else " " for char in value
    )
    return value.strip()


def _normalise_markdown(value: str) -> str:
    value = _safe_text(value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _ollama_page(
    image_path: Path,
    *,
    ollama_url: str,
    model: str,
    max_side: int,
    timeout: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "stream": False,
        "format": OLLAMA_SCHEMA,
        "options": {"temperature": 0},
        "messages": [{
            "role": "user",
            "content": OLLAMA_PROMPT,
            "images": [_ollama_image(image_path, max_side)],
        }],
    }
    response = requests.post(
        f"{ollama_url.rstrip('/')}/api/chat",
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    response_payload = response.json()
    content = response_payload.get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"Ollama returned no content for {image_path.name}")
    try:
        result = json.loads(_strip_code_fence(content))
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Ollama returned invalid JSON for {image_path.name}: {content[:500]}"
        ) from exc
    if not isinstance(result, dict) or not isinstance(result.get("markdown"), str):
        raise RuntimeError(f"Ollama response has an invalid schema for {image_path.name}")
    result["markdown"] = _normalise_markdown(result["markdown"])
    result["warnings"] = [
        _safe_text(str(item)) for item in result.get("warnings", [])
    ]
    if not isinstance(result.get("figures"), list):
        result["figures"] = []
    return result


def _figure_crop(
    page_image: Path,
    figure_dir: Path,
    page: int,
    index: int,
    bbox: Any,
) -> Path | None:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    try:
        from PIL import Image
    except (ImportError, TypeError, ValueError):
        return None
    with Image.open(page_image) as image:
        width, height = image.size
        try:
            coordinates = [float(value) for value in bbox]
        except (TypeError, ValueError):
            return None
        if all(0 <= value <= 1 for value in coordinates):
            left, top, right, bottom = [
                int(value * size)
                for value, size in zip(coordinates, (width, height, width, height))
            ]
        else:
            left, top, right, bottom = [int(value) for value in coordinates]
        left = max(0, min(left, width - 1))
        top = max(0, min(top, height - 1))
        right = max(left + 1, min(right, width))
        bottom = max(top + 1, min(bottom, height))
        if right - left < 20 or bottom - top < 20:
            return None
        crop = image.crop((left, top, right, bottom))
        path = figure_dir / f"page-{page:04d}-figure-{index:02d}.png"
        crop.save(path)
    return path


def _write_page_markdown(
    path: Path,
    page: int,
    markdown: str,
    page_image_relative: str,
    figures: list[FigureResult],
    warnings: list[str],
) -> None:
    lines = [
        PAGE_MARKER.format(page=page),
        f"<!-- source-image: {page_image_relative} -->",
        f"## Страница {page}",
        "",
        markdown or "[ТЕКСТ НЕ РАСПОЗНАН]",
    ]
    for figure in figures:
        lines.extend([
            "",
            f"### Рисунок: {figure.caption or 'без подписи'}",
            "",
            f"![Рисунок на странице {page}]({figure.image_path or page_image_relative})",
            "",
            f"Описание: {figure.description or '[ОПИСАНИЕ НЕ РАСПОЗНАНО]'}",
        ])
    if warnings:
        lines.extend(["", "### Требует проверки", ""])
        lines.extend(f"- {warning}" for warning in warnings)
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def _write_book(path: Path, page_paths: list[Path]) -> None:
    with path.open("w", encoding="utf-8") as output:
        output.write(
            "# Основы методов оптимизации\n\n"
            "> Транскрипция страниц выполнена локальной vision-моделью. "
            "Формулы сохранены в LaTeX; изображения имеют текстовые описания.\n\n"
        )
        for page_path in page_paths:
            page_text = page_path.read_text(encoding="utf-8")
            page_text = page_text.replace("../../pages/", "../pages/")
            page_text = page_text.replace("../../figures/", "../figures/")
            output.write(page_text)
            output.write("\n\n---\n\n")


def prepare_pdf(
    pdf_path: Path,
    output_dir: Path,
    *,
    dpi: int = 300,
    first_page: int = 1,
    last_page: int | None = None,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    max_image_side: int = 1800,
    timeout: int = 300,
) -> dict[str, Any]:
    """Render and transcribe a PDF with a local Ollama vision model."""
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)
    total_pages = _pdf_page_count(pdf_path)
    last_page = total_pages if last_page is None else min(last_page, total_pages)
    if first_page < 1 or first_page > last_page:
        raise ValueError("Invalid page range")

    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    figures_dir = output_dir / "figures"
    texts_dir = output_dir / "ragu_docs" / "pages"
    raw_dir = output_dir / "raw_ollama"
    for directory in (pages_dir, figures_dir, texts_dir, raw_dir):
        directory.mkdir(parents=True, exist_ok=True)

    results: list[PageResult] = []
    page_paths: list[Path] = []
    all_figures: list[FigureResult] = []
    for page in range(first_page, last_page + 1):
        image_path = _render_page(pdf_path, page, pages_dir, dpi)
        raw_path = raw_dir / f"page-{page:04d}.json"
        try:
            result = _ollama_page(
                image_path,
                ollama_url=ollama_url,
                model=model,
                max_side=max_image_side,
                timeout=timeout,
            )
            raw_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            source = "ollama"
        except (OSError, requests.RequestException, RuntimeError) as exc:
            result = {
                "markdown": "[СТРАНИЦА НЕ РАСПОЗНАНА]",
                "figures": [],
                "warnings": [f"Ошибка Ollama: {exc}"],
            }
            raw_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            source = "failed"

        page_figures: list[FigureResult] = []
        for index, figure in enumerate(result.get("figures", []), start=1):
            if not isinstance(figure, dict):
                continue
            crop_path = _figure_crop(image_path, figures_dir, page, index, figure.get("bbox"))
            figure_relative = (
                os.path.relpath(crop_path, texts_dir) if crop_path else
                os.path.relpath(image_path, texts_dir)
            )
            item = FigureResult(
                page=page,
                caption=_safe_text(str(figure.get("caption", ""))),
                description=_safe_text(str(figure.get("description", ""))),
                bbox=figure.get("bbox", []),
                confidence=float(figure.get("confidence", 0)),
                image_path=figure_relative,
            )
            page_figures.append(item)
            all_figures.append(item)

        page_path = texts_dir / f"page-{page:04d}.md"
        _write_page_markdown(
            page_path,
            page,
            result["markdown"],
            os.path.relpath(image_path, texts_dir),
            page_figures,
            result.get("warnings", []),
        )
        page_paths.append(page_path)
        warnings = [str(item) for item in result.get("warnings", [])]
        results.append(PageResult(
            page=page,
            source=source,
            text_path=str(page_path.relative_to(output_dir)),
            image_path=str(image_path.relative_to(output_dir)),
            raw_response_path=str(raw_path.relative_to(output_dir)),
            character_count=len(result["markdown"]),
            figure_count=len(page_figures),
            warnings=warnings,
            needs_review=source == "failed" or bool(warnings),
        ))

    _write_book(output_dir / "ragu_docs" / "book.md", page_paths)
    manifest: dict[str, Any] = {
        "source_pdf": str(pdf_path.resolve()),
        "page_range": [first_page, last_page],
        "total_pdf_pages": total_pages,
        "engine": "ollama",
        "ollama_url": ollama_url,
        "model": model,
        "dpi": dpi,
        "ragu_input": str((output_dir / "ragu_docs").resolve()),
        "pages": [asdict(item) for item in results],
        "figures": [asdict(item) for item in all_figures],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "review_queue.json").write_text(
        json.dumps(
            [asdict(item) for item in results if item.needs_review],
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--max-image-side", type=int, default=1800)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--first-page", type=int, default=1)
    parser.add_argument("--last-page", type=int)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        manifest = prepare_pdf(
            args.pdf,
            args.output_dir,
            dpi=args.dpi,
            first_page=args.first_page,
            last_page=args.last_page,
            model=args.model,
            ollama_url=args.ollama_url,
            max_image_side=args.max_image_side,
            timeout=args.timeout,
        )
    except (OSError, RuntimeError, ValueError, requests.RequestException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Prepared {len(manifest['pages'])} pages in {args.output_dir}")
    print(f"RAGU input: {manifest['ragu_input']}")
    print(f"Review queue: {args.output_dir / 'review_queue.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
