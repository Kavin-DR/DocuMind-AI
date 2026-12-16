
import os
import re
import hashlib
from io import BytesIO
from pathlib import Path

import streamlit as st
import chromadb

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

st.markdown(
    """
    <style>
    button,
    [data-testid="stFileUploader"] button {
        transition: background-color 0.1s ease;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("📚 DocuMind AI")

st.markdown(
    """
    ### Intelligent Document Question Answering

    Upload your PDF documents and ask questions.
    Get AI-powered answers with accurate source citations.
    """
)

st.divider()


# ==========================================
# 2. INITIALIZE SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = 0

if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

if "processing_errors" not in st.session_state:
    st.session_state.processing_errors = []


# ==========================================
# 3. PROJECT PATH AND GEMINI API
# ==========================================

project_folder = Path(__file__).resolve().parent

load_dotenv(project_folder / ".env")

api_key = os.getenv("GEMINI_API_KEY")

# Streamlit Cloud Secrets fallback
if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None

if not api_key:
    st.error(
        "Gemini API key not found. "
        "Configure GEMINI_API_KEY in your .env file "
        "or Streamlit Cloud Secrets."
    )
    st.stop()

gemini_client = genai.Client(api_key=api_key)


# ==========================================
# 4. LOAD MODELS AND DATABASE
# ==========================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_database():

    db_path = project_folder / "vector_db"

    db_path.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(db_path)
    )

    collection = client.get_or_create_collection(
        name="my_documents"
    )

    return collection


with st.spinner("Loading AI models..."):

    model = load_embedding_model()

    collection = load_database()


# ==========================================
# 5. TOKENIZATION AND BM25 SEARCH
# ==========================================

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by",
    "for", "from", "how", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "that", "the", "their",
    "this", "to", "was", "what", "when", "where",
    "which", "who", "with", "you", "your", "have",
    "has", "had", "do", "does", "did"
}


def tokenize(text):

    words = re.findall(r"\w+", text.lower())

    return [
        word for word in words
        if word not in STOP_WORDS
    ]


def keyword_search(question, documents, top_k=5):

    indexed_tokens = []

    for index, document in enumerate(documents):

        tokens = tokenize(document)

        if tokens:
            indexed_tokens.append((index, tokens))

    query_tokens = tokenize(question)

    if not indexed_tokens or not query_tokens:
        return []

    bm25 = BM25Okapi(
        [tokens for _, tokens in indexed_tokens]
    )

    scores = bm25.get_scores(query_tokens)

    ranked_positions = sorted(
        range(len(scores)),
        key=lambda position: scores[position],
        reverse=True
    )

    results = []

    query_word_set = set(query_tokens)

    for position in ranked_positions:

        original_index, tokens = indexed_tokens[position]

        # Include only documents containing query keywords.
        if query_word_set.intersection(tokens):

            results.append(original_index)

        if len(results) >= top_k:
            break

    return results


# ==========================================
# 6. DOCUMENT MANAGER SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📚 DocuMind AI")

    st.caption("Your AI-powered document assistant")

    st.divider()

    st.subheader("📊 Database Statistics")

    stored_data = collection.get(
        include=["metadatas"]
    )

    document_names = set()

    for metadata in stored_data["metadatas"]:

        if metadata and "source" in metadata:

            document_names.add(metadata["source"])

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Chunks",
            collection.count()
        )

    with col2:

        st.metric(
            "Total PDFs",
            len(document_names)
        )

    st.divider()

    st.subheader("📂 Uploaded Documents")

    if document_names:

        for document in sorted(document_names):

            st.write(f"📄 {document}")

    else:

        st.caption("No PDFs processed yet.")

    st.divider()

    st.subheader("💬 Chat Controls")

    if st.button("🗑️ Clear Chat History"):

        st.session_state.messages = []

        st.rerun()


# ==========================================
# 7. MULTIPLE PDF UPLOAD AND PROCESSING
# ==========================================

st.subheader("📤 Upload Your Documents")

st.caption(
    "Upload multiple PDF files and let DocuMind AI "
    "understand their content."
)

uploaded_files = st.file_uploader(
    "📄 Choose your PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="You can upload multiple PDF files at once."
)


if uploaded_files:

    st.write("### 📂 Selected PDF Files")

    for uploaded_file in uploaded_files:

        st.write(f"📄 {uploaded_file.name}")

    if st.button(
        "⚙️ Process All PDFs",
        type="primary"
    ):

        processed_files = 0
        total_chunks = 0

        st.session_state.processing_errors = []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        with st.spinner("Processing PDF documents..."):

            for uploaded_file in uploaded_files:

                try:

                    file_bytes = uploaded_file.getvalue()

                    file_hash = hashlib.sha256(
                        file_bytes
                    ).hexdigest()

                    reader = PdfReader(
                        BytesIO(file_bytes)
                    )

                    chunks = []

                    metadatas = []

                    # Extract text page by page.
                    for page_number, page in enumerate(
                        reader.pages,
                        start=1
                    ):

                        page_text = page.extract_text() or ""

                        if not page_text.strip():
                            continue

                        page_chunks = splitter.split_text(
                            page_text
                        )

                        for chunk in page_chunks:

                            chunks.append(chunk)

                            metadatas.append({

                                "source": uploaded_file.name,

                                "page": page_number,

                                "chunk_number": len(chunks) - 1,

                                "file_hash": file_hash

                            })

                    if not chunks:

                        st.warning(
                            f"No readable text found in "
                            f"{uploaded_file.name}."
                        )

                        continue

                    # Create embeddings.
                    embeddings = model.encode(
                        chunks,
                        convert_to_numpy=True,
                        show_progress_bar=False
                    )

                    # Remove old chunks of the same PDF.
                    existing = collection.get(
                        where={
                            "file_hash": file_hash
                        }
                    )

                    if existing["ids"]:

                        collection.delete(
                            ids=existing["ids"]
                        )

                    # Generate unique chunk IDs.
                    ids = [

                        f"{file_hash[:16]}_chunk_{i}"

                        for i in range(len(chunks))

                    ]

                    # Store in ChromaDB.
                    collection.upsert(
                        ids=ids,
                        documents=chunks,
                        embeddings=embeddings.tolist(),
                        metadatas=metadatas
                    )

                    processed_files += 1

                    total_chunks += len(chunks)

                    st.success(
                        f"✅ {uploaded_file.name} "
                        f"processed successfully!"
                    )

                except Exception as error:

                    st.session_state.processing_errors.append(
                        f"{uploaded_file.name}: {error}"
                    )

        # Save processing statistics.
        st.session_state.processed_files = processed_files

        st.session_state.total_chunks = total_chunks

        st.rerun()


# ==========================================
# 8. PROCESSING SUMMARY
# ==========================================

if st.session_state.processed_files > 0:

    st.divider()

    st.subheader("📊 Processing Summary")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "PDFs Processed",
            st.session_state.processed_files
        )

    with col2:

        st.metric(
            "Chunks Processed",
            st.session_state.total_chunks
        )

    with col3:

        st.metric(
            "Total Database Chunks",
            collection.count()
        )


if st.session_state.processing_errors:

    st.warning("Some PDFs could not be processed.")

    for error in st.session_state.processing_errors:

        st.error(error)


# ==========================================
# 9. CHAT INTERFACE
# ==========================================

st.divider()

st.subheader("💬 Chat with Your Documents")

if collection.count() == 0:

    st.info(
        "Upload and process PDFs before asking questions."
    )

else:

    st.success(
        f"{collection.count()} document chunks "
        "available for searching."
    )


# Display previous messages.
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# IMPORTANT:
# Keep chat_input outside the collection.count() condition.
# This ensures the question box remains visible.

question = st.chat_input(
    "💬 Ask anything about your uploaded documents..."
)


if question:

    if collection.count() == 0:

        st.warning(
            "Please upload and process at least one PDF first."
        )

    else:

        # Save user message.
        st.session_state.messages.append({

            "role": "user",

            "content": question

        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    # ==================================
                    # 9A. QUERY EXPANSION
                    # ==================================

                    search_queries = [question]

                    lower_question = question.lower()

                    if "skill" in lower_question:

                        search_queries.append(
                            question
                            + " technical skills programming languages "
                            + "frontend backend databases cloud DevOps "
                            + "concepts tools"
                        )

                    if any(word in lower_question for word in [

                        "project",
                        "projects",
                        "developed",
                        "built"

                    ]):

                        search_queries.append(
                            question
                            + " resume projects project title "
                            + "project description technologies used "
                            + "tools frameworks implementation"
                        )

                    # ==================================
                    # 9B. SEMANTIC SEARCH
                    # ==================================

                    query_embeddings = model.encode(
                        search_queries,
                        convert_to_numpy=True
                    ).tolist()

                    semantic_results = collection.query(

                        query_embeddings=query_embeddings,

                        n_results=min(
                            8,
                            collection.count()
                        ),

                        include=[
                            "documents",
                            "metadatas",
                            "distances"
                        ]

                    )

                    # ==================================
                    # 9C. RECIPROCAL RANK FUSION
                    # ==================================

                    rrf_scores = {}

                    chunk_data = {}

                    rrf_constant = 60

                    # Combine semantic rankings.
                    for result_ids, result_docs, result_metas in zip(

                        semantic_results["ids"],

                        semantic_results["documents"],

                        semantic_results["metadatas"]

                    ):

                        for rank, (
                            chunk_id,
                            document,
                            metadata
                        ) in enumerate(

                            zip(
                                result_ids,
                                result_docs,
                                result_metas
                            ),

                            start=1

                        ):

                            rrf_scores[chunk_id] = (

                                rrf_scores.get(chunk_id, 0)

                                + 1 / (rrf_constant + rank)

                            )

                            chunk_data[chunk_id] = (
                                document,
                                metadata
                            )

                    # ==================================
                    # 9D. KEYWORD SEARCH
                    # ==================================

                    all_data = collection.get(

                        include=[
                            "documents",
                            "metadatas"
                        ]

                    )

                    all_documents = all_data["documents"]

                    all_metadatas = all_data["metadatas"]

                    all_ids = all_data["ids"]

                    keyword_indices = keyword_search(

                        question,

                        all_documents,

                        top_k=5

                    )

                    for rank, index in enumerate(
                        keyword_indices,
                        start=1
                    ):

                        chunk_id = all_ids[index]

                        rrf_scores[chunk_id] = (

                            rrf_scores.get(chunk_id, 0)

                            + 1 / (rrf_constant + rank)

                        )

                        chunk_data[chunk_id] = (

                            all_documents[index],

                            all_metadatas[index]

                        )

                    # ==================================
                    # 9E. COMBINE AND RANK RESULTS
                    # ==================================

                    ranked_ids = sorted(

                        rrf_scores,

                        key=lambda chunk_id: rrf_scores[chunk_id],

                        reverse=True

                    )[:8]

                    documents = [

                        chunk_data[chunk_id][0]

                        for chunk_id in ranked_ids

                    ]

                    metadatas = [

                        chunk_data[chunk_id][1]

                        for chunk_id in ranked_ids

                    ]

                    # ==================================
                    # 9F. CHECK RETRIEVED DOCUMENTS
                    # ==================================

                    if not documents:

                        assistant_response = (

                            "I don't know based on the provided "
                            "documents. No relevant document "
                            "chunks were found."

                        )

                    else:

                        # ==================================
                        # 9G. DISPLAY RETRIEVED CHUNKS
                        # ==================================

                        with st.expander(
                            "🔍 View Retrieved Document Chunks"
                        ):

                            for index, (
                                document,
                                metadata
                            ) in enumerate(

                                zip(documents, metadatas),

                                start=1

                            ):

                                st.write(f"### Chunk {index}")

                                st.write(
                                    "Source:",
                                    metadata.get("source", "Unknown")
                                )

                                st.write(
                                    "Page:",
                                    metadata.get("page", "Unknown")
                                )

                                st.write(document)

                                st.divider()

                        # ==================================
                        # 9H. PREPARE CONTEXT
                        # ==================================

                        context = "\n\n".join(

                            [

                                f"Source: {metadata.get('source', 'Unknown')}, "
                                f"Page: {metadata.get('page', 'Unknown')}\n"
                                f"{document}"

                                for document, metadata in zip(
                                    documents,
                                    metadatas
                                )

                            ]

                        )

                        # ==================================
                        # 9I. GEMINI PROMPT
                        # ==================================

                        prompt = f"""
You are an intelligent document question-answering assistant.

Answer the user's question using the provided document context.

Instructions:

1. Carefully read all provided document chunks.
2. Find information relevant to the user's question.
3. Combine related information from different chunks when necessary.
4. Give a clear, simple and accurate answer.
5. For questions about skills, include relevant categories
   supported by the context.
6. Do not assume information is missing just because
   the wording differs.
7. You may add general knowledge to explain a topic mentioned
   in the documents, but clearly label it as additional explanation.
8. If the requested information is absent from the context,
   say: "I don't know based on the provided documents."
9. Never invent facts, project details, or citations.
10. Use the supplied context as evidence about the documents.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

                        # ==================================
                        # 9J. GENERATE ANSWER
                        # ==================================

                        response = gemini_client.models.generate_content(

                            model="gemini-3.5-flash-lite",

                            contents=prompt

                        )

                        answer = response.text

                        if answer and answer.strip():

                            assistant_response = answer.strip()

                            # ==================================
                            # 9K. SOURCE CITATIONS
                            # ==================================

                            unique_sources = set()

                            citations = []

                            for metadata in metadatas:

                                citation = (

                                    metadata.get("source", "Unknown"),

                                    metadata.get("page", "Unknown")

                                )

                                if citation not in unique_sources:

                                    unique_sources.add(citation)

                                    citations.append(

                                        f"- **{citation[0]}** "
                                        f"— Page {citation[1]}"

                                    )

                            if citations:

                                assistant_response += (

                                    "\n\n### 📚 Source Citations\n"

                                    + "\n".join(citations)

                                )

                        else:

                            assistant_response = (
                                "The model did not return an answer."
                            )

                    # ==================================
                    # 9L. DISPLAY AND SAVE ANSWER
                    # ==================================

                    st.markdown(assistant_response)

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": assistant_response

                    })

                except Exception as error:

                    error_message = (

                        "An error occurred while generating "
                        f"the answer: {error}"

                    )

                    st.error(error_message)

                    st.session_state.messages.append({

                        "role": "assistant",

                        "content": error_message

                    })


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
<div style="text-align: center; color: gray;">
<h4>📚 DocuMind AI</h4>
<p>Intelligent Document Question Answering System</p>
<p>Powered by Streamlit, ChromaDB, Sentence Transformers & Gemini AI</p>
<p>Developed as an AI/ML Project</p>
</div>
    """,
    unsafe_allow_html=True
)