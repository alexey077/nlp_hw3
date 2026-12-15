import argparse
import json
from pathlib import Path

import pymupdf

from .corpus import DATA, read_json


def extract_pages(directory: Path, ocr: bool, tessdata: str | None) -> list[dict]:
    records = []
    for source_id, source in read_json(DATA / "sources.json").items():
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
    parser.add_argument("--ocr", action="store_true", help="Запускает Tesseract для страниц сканов")
    parser.add_argument("--tessdata", help="Каталог языковых файлов Tesseract")
    args = parser.parse_args()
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
