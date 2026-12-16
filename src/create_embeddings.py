
from pypdf import PdfReader
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# Get project folder
project_folder = Path(__file__).resolve().parent.parent

# PDF location
pdf_path = project_folder / "documents" / "sample.pdf"

# Read PDF
reader = PdfReader(str(pdf_path))

# Extract text
full_text = ""

for page in reader.pages:
    text = page.extract_text() or ""
    full_text += text + "\n"

# Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_text(full_text)

print("Total chunks:", len(chunks))

# Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert chunks into embeddings
embeddings = model.encode(
    chunks,
    convert_to_numpy=True,
    show_progress_bar=True
)

# Display results
print("\nEmbeddings created successfully!")

print("Number of embeddings:", len(embeddings))
print("Vector dimensions:", embeddings.shape)

# Display first 10 values of first vector
print("\nFirst embedding:")
print(embeddings[0][:10])
