
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Get project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Connect to existing ChromaDB
db_path = project_folder / "vector_db"

client = chromadb.PersistentClient(
    path=str(db_path)
)

# 3. Access stored collection
collection = client.get_collection(
    name="my_documents"
)

# 4. Load the same embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 5. Get user question
question = input("\nAsk a question about your PDF: ")

# 6. Convert question into embedding
question_embedding = model.encode(
    question
).tolist()

# 7. Search ChromaDB
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=min(3, collection.count())
)

# 8. Display relevant chunks
print("\nRelevant information found:\n")

for i, document in enumerate(results["documents"][0]):
    metadata = results["metadatas"][0][i]
    distance = results["distances"][0][i]

    print(f"--- Result {i + 1} ---")
    print("Source:", metadata["source"])
    print("Chunk:", metadata["chunk_number"])
    print("Distance:", round(distance, 4))
    print("Content:", document)
    print()
