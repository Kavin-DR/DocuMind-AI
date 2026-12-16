
from pypdf import PdfReader
from pathlib import Path

# Get project folder
project_folder = Path(__file__).resolve().parent.parent

# PDF location
pdf_path = project_folder / "documents" / "sample.pdf"

# Check PDF
if not pdf_path.exists():
    print("PDF file not found!")

else:
    reader = PdfReader(str(pdf_path))

    print("PDF loaded successfully!")
    print("Total pages:", len(reader.pages))

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        print(f"\n--- Page {page_number} ---")
        print(text)
