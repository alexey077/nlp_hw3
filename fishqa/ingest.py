import argparse
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

import pymupdf

from .corpus import DATA, read_json


def download_pdfs(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for source in read_json(DATA / "sources.json").values():
        url = source.get("pdf_url")
        if not url:
            continue
        destination = directory / source["filename"]
        if destination.is_file():
            continue
        partial = destination.with_suffix(".download")
        request = Request(url, headers={"User-Agent": "WhereIsFishQA/1.0 (academic project)"})
        try:
            with urlopen(request, timeout=90) as response, partial.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            with pymupdf.open(partial, filetype="pdf") as document:
                if not document.is_pdf or document.page_count < 1:
                    raise ValueError(f"Пустой PDF: {destination.name}")
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
        print(f"Загружен {destination.name}", flush=True)


def extract_pages(directory: Path, ocr: bool, tessdata: str | None) -> list[dict]:
    records = []
    for source_id, source in read_json(DATA / "sources.json").items():
        if not source.get("pdf_url"):
            continue
        path = directory / source["filename"]
        if not path.is_file():
            print(f"Пропущен отсутствующий PDF: {path.name}")
            continue
        empty = 0
        with pymupdf.open(path) as document:
            for number, page in enumerate(document, 1):
                content = page.get_text(sort=True).strip()
                if len(content) < 80 and ocr:
                    textpage = page.get_textpage_ocr(language="rus+eng", dpi=200, full=True, tessdata=tessdata)
                    content = page.get_text(textpage=textpage, sort=True).strip()
                if len(content) < 80:
                    empty += 1
                    continue
                records.append({
                    "id": f"{source_id}:p{number}", "source": source_id, "pdf_page": number,
                    "locator": f"страница PDF {number}", "text": content,
                })
        print(f"{path.name}: {number - empty} из {number} страниц с текстом")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Извлекает текст PDF с привязкой к страницам")
    parser.add_argument("--pdf-dir", type=Path, default=DATA / "pdfs")
    parser.add_argument("--output", type=Path, default=DATA / "index.jsonl")
    parser.add_argument("--download", action="store_true", help="Загружает отсутствующие PDF по списку источников")
    parser.add_argument("--ocr", action="store_true", help="Запускает Tesseract для страниц сканов")
    parser.add_argument("--tessdata", help="Каталог языковых файлов Tesseract")
    args = parser.parse_args()
    if args.download:
        download_pdfs(args.pdf_dir)
    records = extract_pages(args.pdf_dir, args.ocr, args.tessdata)
    if not records:
        parser.error("Нет доступных страниц с текстом. Проверьте имена PDF и режим OCR.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    print(f"Сохранено {len(records)} страниц в {args.output}")


if __name__ == "__main__":
    main()
