
from pathlib import Path
import os

import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv

# Find the main project folder
project_folder = Path(__file__).resolve().parent.parent

# Load API key from .env
load_dotenv(project_folder / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found. Check your .env file.")

# Connect to Gemini
gemini_client = genai.Client(api_key=api_key)

# Connect to ChromaDB
db_path = project_folder / "vector_db"

chroma_client = chromadb.PersistentClient(path=str(db_path))
collection = chroma_client.get_collection(name="my_documents")

# Load the same embedding model used during storage
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Ask the user a question
question = input("\nAsk a question about your PDF: ")

# Convert question into an embedding
question_embedding = embedding_model.encode(question).tolist()

# Search for relevant document chunks
if collection.count() == 0:
    raise ValueError("Your ChromaDB collection is empty.")

results = collection.query(
    query_embeddings=[question_embedding],
    n_results=min(6, collection.count())
)

# Collect retrieved chunks
documents = results["documents"][0]
metadatas = results["metadatas"][0]

context = "\n\n".join(
    [
        f"Source: {metadata['source']}, Page: {metadata['page']}\n{document}"
        for document, metadata in zip(documents, metadatas)
    ]
)
print("\n========== RETRIEVED CONTEXT ==========")
print(context)

# Create a prompt for Gemini

prompt = f"""
You are an intelligent document question-answering assistant.

Answer the user's question using the information in the document context.

Instructions:
1. Identify relevant information from all the provided chunks.
2. Combine related information when necessary.
3. Give a clear and simple answer.
4. You may explain a concept using general knowledge when the document
   mentions the concept but does not fully explain it.
5. Clearly distinguish document information from additional explanation.
6. If the document does not mention the requested topic at all,
   say: "I don't know based on the provided document."

Document context:
{context}

User question:
{question}

Answer:
"""


# Generate the answer
response = gemini_client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

print("\n========== FINAL ANSWER ==========")
print(response.text)

print("\n========== SOURCE CITATIONS ==========")

for metadata in metadatas:
    print(
        f"File: {metadata['source']} | "
        f"Page: {metadata['page']} | "
        f"Chunk: {metadata['chunk_number']}"
    )
