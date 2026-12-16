
from pypdf import PdfReader
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Get project folder
project_folder = Path(__file__).resolve().parent.parent

# PDF location
pdf_path = project_folder / "documents" / "sample.pdf"

# Read PDF
reader = PdfReader(str(pdf_path))

# Extract all text
full_text = ""

for page in reader.pages:
    text = page.extract_text() or ""
    full_text += text + "\n"

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Split text into chunks
chunks = text_splitter.split_text(full_text)

# Display results
print("Total characters:", len(full_text))
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i + 1} ---")
    print(chunk)
