
from pathlib import Path
import os
import time
import random

import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

project_folder = Path(__file__).resolve().parent.parent

# Load API key from .env
load_dotenv(project_folder / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "Gemini API key not found. Check your .env file."
    )


# ==========================================
# 2. CONNECT TO GEMINI
# ==========================================

gemini_client = genai.Client(api_key=api_key)


# ==========================================
# 3. CONNECT TO CHROMADB
# ==========================================

db_path = project_folder / "vector_db"

chroma_client = chromadb.PersistentClient(
    path=str(db_path)
)

collection = chroma_client.get_collection(
    name="my_documents"
)


# ==========================================
# 4. LOAD EMBEDDING MODEL
# ==========================================

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# 5. GET USER QUESTION
# ==========================================

question = input("\nAsk a question about your PDF: ").strip()

if not question:
    raise ValueError("Please enter a question.")


# ==========================================
# 6. CREATE QUESTION EMBEDDING
# ==========================================

question_embedding = embedding_model.encode(
    question
).tolist()


# ==========================================
# 7. SEARCH DOCUMENT CHUNKS
# ==========================================

if collection.count() == 0:
    raise ValueError("Your ChromaDB collection is empty.")

results = collection.query(
    query_embeddings=[question_embedding],
    n_results=min(6, collection.count())
)

documents = results["documents"][0]
metadatas = results["metadatas"][0]


# ==========================================
# 8. BUILD DOCUMENT CONTEXT
# ==========================================

context = "\n\n".join(
    [
        f"Source: {metadata.get('source', 'Unknown')}, "
        f"Page: {metadata.get('page', 'Unknown')}\n{document}"
        for document, metadata in zip(documents, metadatas)
    ]
)

print("\n========== RETRIEVED CONTEXT ==========")
print(context)


# ==========================================
# 9. CREATE GEMINI PROMPT
# ==========================================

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


# ==========================================
# 10. GENERATE ANSWER WITH AUTOMATIC RETRIES
# ==========================================

response = None
max_retries = 3

for attempt in range(max_retries):

    try:
        print(
            f"\nGenerating answer... "
            f"Attempt {attempt + 1}/{max_retries}"
        )

        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        break

    except Exception as e:

        error_message = str(e).upper()

        if "503" in error_message or "UNAVAILABLE" in error_message:

            if attempt < max_retries - 1:

                wait_time = (
                    2 ** (attempt + 1) + random.uniform(0, 1)
                )

                print(
                    f"\nGemini is temporarily unavailable."
                    f"\nRetrying in {wait_time:.1f} seconds..."
                )

                time.sleep(wait_time)

            else:
                print(
                    "\nGemini is still unavailable after "
                    "3 attempts. Please try again later."
                )
                raise

        else:
            raise


# ==========================================
# 11. CHECK RESPONSE
# ==========================================

if response is None:
    raise RuntimeError("Unable to generate an answer.")

if not response.text:
    raise RuntimeError("Gemini returned an empty response.")


# ==========================================
# 12. DISPLAY FINAL ANSWER
# ==========================================

print("\n========== FINAL ANSWER ==========")
print(response.text)


# ==========================================
# 13. DISPLAY SOURCE CITATIONS
# ==========================================

print("\n========== SOURCE CITATIONS ==========")

for metadata in metadatas:

    print(
        f"File: {metadata.get('source', 'Unknown')} | "
        f"Page: {metadata.get('page', 'Unknown')} | "
        f"Chunk: {metadata.get('chunk_number', 'Unknown')}"
    )
