
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# 1. Get project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Read PDF
pdf_path = project_folder / "documents" / "sample.pdf"

reader = PdfReader(str(pdf_path))

# 3. Split each page separately
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = []
metadatas = []

for page_number, page in enumerate(reader.pages, start=1):

    text = page.extract_text() or ""

    if not text.strip():
        continue

    page_chunks = splitter.split_text(text)

    for chunk in page_chunks:

        chunks.append(chunk)

        metadatas.append({
            "source": "sample.pdf",
            "page": page_number,
            "chunk_number": len(chunks) - 1
        })

print("Total chunks:", len(chunks))

if not chunks:
    raise ValueError("No text found in the PDF!")

# 4. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(
    chunks,
    convert_to_numpy=True,
    show_progress_bar=True
)

# 5. Connect to ChromaDB
db_path = project_folder / "vector_db"

client = chromadb.PersistentClient(
    path=str(db_path)
)

collection = client.get_or_create_collection(
    name="my_documents"
)

# 6. Remove old records before rebuilding
existing_ids = collection.get()["ids"]

if existing_ids:
    collection.delete(ids=existing_ids)

# 7. Store new chunks with page metadata
ids = [f"chunk_{i}" for i in range(len(chunks))]

collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)

# 8. Display database information
print("\nDocuments stored successfully!")

print("Total stored chunks:", collection.count())
print("Database location:", db_path)

print("\nSample metadata:")
for i in range(min(5, len(metadatas))):
    print(metadatas[i])
