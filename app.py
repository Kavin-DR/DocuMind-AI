import os
import re
import hashlib
import uuid
import traceback
import time
import random
from io import BytesIO
from pathlib import Path
from datetime import datetime, timezone

import streamlit as st
from dotenv import load_dotenv

# Load project-local environment variables BEFORE importing modules that read them.
project_folder = Path(__file__).resolve().parent
load_dotenv(project_folder / ".env", override=False)

# Streamlit requires page configuration before other Streamlit UI commands.
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from google import genai
from rank_bm25 import BM25Okapi

from styles import apply_dark_theme
apply_dark_theme()

try:
    from mongodb import chat_collection, search_collection
    from auth import register_user, login_user
except Exception as exc:
    st.error("DocuMind AI could not connect to MongoDB.")
    st.error(str(exc))
    st.info("Check MONGO_URI in your project .env file. Use the Database Access username/password (not your Atlas website login), and URL-encode special characters in the password.")
    st.stop()
    print(f"DocuMind error: {exc}")
traceback.print_exc()

def get_secret(name: str):
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return None

api_key = get_secret("GEMINI_API_KEY")
if not api_key:
    st.error("Gemini API key not found. Add GEMINI_API_KEY to .env or Streamlit Cloud Secrets.")
    st.stop()

gemini_client = genai.Client(api_key=api_key)
gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()

def generate_gemini_answer(prompt, max_attempts=3):
    """Retry temporary Gemini availability errors."""

    for attempt in range(max_attempts):
        try:
            response = gemini_client.models.generate_content(
                model=gemini_model,
                contents=prompt,
            )
            return response

        except Exception as exc:
            error_message = str(exc).upper()

            status_code = (
                getattr(exc, "code", None)
                or getattr(exc, "status_code", None)
            )

            temporary_error = (
                str(status_code) in {"408", "500", "502", "503", "504"}
                or any(term in error_message for term in [
                    "UNAVAILABLE",
                    "SERVICE UNAVAILABLE",
                    "INTERNAL SERVER ERROR",
                    "GATEWAY TIMEOUT",
                    "DEADLINE EXCEEDED",
                ])
            )

            if not temporary_error or attempt == max_attempts - 1:
                raise

            wait_time = 2 ** (attempt + 1) + random.uniform(0, 1)

            print(
                f"Gemini temporarily unavailable. "
                f"Retrying in {wait_time:.1f} seconds. "
                f"Attempt {attempt + 1}/{max_attempts}"
            )

            time.sleep(wait_time)

    raise RuntimeError("Gemini could not generate an answer.")


# ---------------------------------------------------------
# 2. SESSION STATE
# ---------------------------------------------------------
defaults = {
    "user": None,
    "messages": [],
    "conversation_id": None,
    "conversation_title": "New conversation",
    "auth_mode": "login",
    "processed_files": 0,
    "total_chunks": 0,
    "processing_errors": [],
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------------------------------------------------------
# 3. AUTHENTICATION SCREEN
# ---------------------------------------------------------


def render_auth():
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.markdown(
            """
            <div class="dm-hero" style="margin-top:3rem; min-height:350px;">
                <div class="dm-eyebrow">YOUR DOCUMENT WORKSPACE</div>
                <h1>Knowledge, within reach.</h1>
                <p>Search your PDFs, ask questions, and get clear answers grounded in your documents.</p>
                <br>
                <div class="dm-muted">
                    ● Secure account access &nbsp;
                    ● Source citations &nbsp;
                    ● AI-powered retrieval
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<div style="height:2rem"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dm-brand">DocuMind <span>AI</span></div>',
            unsafe_allow_html=True
        )
        st.caption("Sign in to your document workspace")

        if st.session_state.pop("force_login_radio", False):
            st.session_state["account_mode_radio"] = "Sign in"

        if "account_mode_radio" not in st.session_state:
            st.session_state["account_mode_radio"] = "Sign in"

        mode = st.radio(
            "Account",
            ["Sign in", "Create account"],
            horizontal=True,
            key="account_mode_radio",
            label_visibility="collapsed",
        )

        st.session_state.auth_mode = (
            "login" if mode == "Sign in" else "register"
        )

        if st.session_state.auth_mode == "login":
            with st.form("login_form"):
                email = st.text_input(
                    "Email address",
                    placeholder="you@example.com"
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Your password"
                )
                submitted = st.form_submit_button(
                    "Sign in",
                    use_container_width=True
                )

            if submitted:
                user = login_user(email, password)

                if user:
                    st.session_state.user = user
                    st.session_state.messages = []
                    st.session_state.conversation_id = None
                    st.rerun()
                else:
                    st.error("Email or password is incorrect.")

        else:
            with st.form("register_form"):
                name = st.text_input(
                    "Full name",
                    placeholder="Your name"
                )
                email = st.text_input(
                    "Email address",
                    placeholder="you@example.com"
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    help="Use at least 8 characters."
                )
                confirm = st.text_input(
                    "Confirm password",
                    type="password"
                )

                submitted = st.form_submit_button(
                    "Create account",
                    use_container_width=True
                )

            if submitted:
                if password != confirm:
                    st.error("The passwords do not match.")
                else:
                    ok, message = register_user(name, email, password)

                    if ok:
                        st.session_state.auth_mode = "login"
                        st.session_state.force_login_radio = True
                        st.rerun()
                    else:
                        st.error(message)


if not st.session_state.user:
    render_auth()
    st.stop()

user = st.session_state.user
user_id = user["id"]

# ---------------------------------------------------------
# 4. USER-SCOPED VECTOR DATABASE
# ---------------------------------------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_database():
    db_path = project_folder / "vector_db"
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))
    return client.get_or_create_collection(name="my_documents")

with st.spinner("Preparing your workspace..."):
    model = load_embedding_model()
    collection = load_database()

def get_user_documents():
    return collection.get(
        where={"user_id": user_id},
        include=["documents", "metadatas"],
    )

def get_user_document_names():
    data = collection.get(where={"user_id": user_id}, include=["metadatas"])
    names = set()
    for meta in data.get("metadatas") or []:
        if meta and meta.get("source"):
            names.add(meta["source"])
    return sorted(names)

# ---------------------------------------------------------
# 5. SEARCH HELPERS
# ---------------------------------------------------------
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "i", "in", "is", "it", "me", "my", "of", "on", "or",
    "that", "the", "their", "this", "to", "was", "what", "when",
    "where", "which", "who", "with", "you", "your", "have", "has",
    "had", "do", "does", "did",
}

def tokenize(text):
    return [w for w in re.findall(r"\w+", (text or "").lower()) if w not in STOP_WORDS]

def keyword_search(question, documents, top_k=5):
    indexed = [(i, tokenize(doc)) for i, doc in enumerate(documents)]
    indexed = [(i, tokens) for i, tokens in indexed if tokens]
    query_tokens = tokenize(question)
    if not indexed or not query_tokens:
        return []
    bm25 = BM25Okapi([tokens for _, tokens in indexed])
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(range(len(scores)), key=lambda p: scores[p], reverse=True)
    query_words = set(query_tokens)
    results = []
    for pos in ranked:
        original_index, tokens = indexed[pos]
        if query_words.intersection(tokens):
            results.append(original_index)
        if len(results) >= top_k:
            break
    return results

# ---------------------------------------------------------
# 6. MONGODB CHAT HISTORY HELPERS
# ---------------------------------------------------------
def start_new_chat():
    st.session_state.messages = []
    st.session_state.conversation_id = str(uuid.uuid4())
    st.session_state.conversation_title = "New conversation"

def persist_messages():
    if not st.session_state.conversation_id:
        st.session_state.conversation_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    chat_collection.update_one(
        {"user_id": user_id, "conversation_id": st.session_state.conversation_id},
        {
            "$set": {
                "user_id": user_id,
                "conversation_id": st.session_state.conversation_id,
                "title": st.session_state.conversation_title,
                "messages": st.session_state.messages,
                "updated_at": now,
            },
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )

def load_conversation(conversation_id):
    doc = chat_collection.find_one(
        {"user_id": user_id, "conversation_id": conversation_id}
    )
    if doc:
        st.session_state.conversation_id = conversation_id
        st.session_state.conversation_title = doc.get("title", "Conversation")
        st.session_state.messages = doc.get("messages", [])
        st.rerun()

# ---------------------------------------------------------
# 7. SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="dm-brand">◈ DocuMind <span>AI</span></div>', unsafe_allow_html=True)
    st.caption("Your intelligent document workspace")
    st.divider()

    if st.button("＋  New chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    st.markdown("#### WORKSPACE")
    st.caption("Chat history")
    recent_chats = list(
        chat_collection.find(
            {"user_id": user_id},
            {"conversation_id": 1, "title": 1, "updated_at": 1},
        ).sort("updated_at", -1).limit(15)
    )
    if recent_chats:
        options = {
            f"{item.get('title', 'Conversation')[:35]} · {item.get('conversation_id', '')[:6]}":
            item["conversation_id"]
            for item in recent_chats
        }
        labels = list(options.keys())
        selected_label = st.selectbox(
            "Previous conversations",
            ["Select a conversation"] + labels,
            label_visibility="collapsed",
        )
        if selected_label != "Select a conversation":
            selected_id = options[selected_label]
            if selected_id != st.session_state.conversation_id:
                load_conversation(selected_id)
    
    else:
        st.caption("Your saved conversations will appear here.")

    # CHAT CONTROLS
    st.divider()
    st.markdown("#### CHAT CONTROLS")

    if st.button("🧹 Clear Current Chat", use_container_width=True):
        st.session_state["confirm_clear_chat"] = True

    if st.session_state.get("confirm_clear_chat", False):
        st.warning("Clear the current conversation?")
        col1, col2 = st.columns(2)

        if col1.button("Yes, clear", key="confirm_chat_clear"):
            st.session_state.messages = []
            persist_messages()
            st.session_state["confirm_clear_chat"] = False
            st.rerun()

        if col2.button("Cancel", key="cancel_chat_clear"):
            st.session_state["confirm_clear_chat"] = False
            st.rerun()

    if st.button("🗑️ Clear All History", use_container_width=True):
        st.session_state["confirm_clear_history"] = True

    if st.session_state.get("confirm_clear_history", False):
        st.warning("Delete all saved chat and search history?")
        col1, col2 = st.columns(2)

        if col1.button("Yes, delete all", key="confirm_history_clear"):
            chat_collection.delete_many({"user_id": user_id})
            search_collection.delete_many({"user_id": user_id})

            start_new_chat()

            st.session_state["confirm_clear_history"] = False
            st.rerun()

        if col2.button("Cancel", key="cancel_history_clear"):
            st.session_state["confirm_clear_history"] = False
            st.rerun()

    st.divider()
    st.markdown("#### YOUR LIBRARY")

    names = get_user_document_names()
    if names:
        for name in names[:8]:
            st.caption("▤  " + name)
        if len(names) > 8:
            st.caption(f"+ {len(names) - 8} more documents")
    else:
        st.caption("No PDFs uploaded yet.")

    st.divider()
    st.markdown("#### SEARCH HISTORY")
    recent_searches = list(
        search_collection.find(
            {"user_id": user_id},
            {"question": 1, "created_at": 1},
        ).sort("created_at", -1).limit(5)
    )
    if recent_searches:
        for search_item in recent_searches:
            st.caption("⌕  " + search_item.get("question", "")[:70])
    else:
        st.caption("Your recent questions will appear here.")

    st.divider()
    st.markdown("#### DOCUMENT STATS")
    user_data = get_user_documents()
    chunk_count = len(user_data.get("ids") or [])
    col_a, col_b = st.columns(2)
    col_a.metric("PDFs", len(names))
    col_b.metric("Chunks", chunk_count)

    st.divider()
    st.caption(f"Signed in as **{user.get('name', 'User')}**")
    st.caption(user.get("email", ""))
    if st.button("Log out", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# ---------------------------------------------------------
# 8. MAIN DASHBOARD
# ---------------------------------------------------------
st.markdown(
    """
    <div class="dm-hero">
      <div class="dm-eyebrow">AI DOCUMENT WORKSPACE</div>
      <h1>Understand your documents.</h1>
      <p>Upload PDFs, ask questions, and explore reliable answers with source citations.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

top1, top2, top3 = st.columns(3)
with top1:
    st.markdown('<div class="dm-card"><div class="dm-card-title">⌕ Smart retrieval</div><div class="dm-muted">Semantic and keyword search work together to find relevant passages.</div></div>', unsafe_allow_html=True)
with top2:
    st.markdown('<div class="dm-card"><div class="dm-card-title">✦ AI assistant</div><div class="dm-muted">Get clear answers grounded in the PDFs in your workspace.</div></div>', unsafe_allow_html=True)
with top3:
    st.markdown('<div class="dm-card"><div class="dm-card-title">↗ Source citations</div><div class="dm-muted">Trace answers back to document names and page numbers.</div></div>', unsafe_allow_html=True)

st.write("")
st.markdown("### Add documents")
st.caption("Upload one or more PDF files. Documents are stored under your account.")
uploaded_files = st.file_uploader(
    "Drop PDF files here or browse",
    type=["pdf"],
    accept_multiple_files=True,
    help="You can select multiple PDF files.",
)

if uploaded_files:
    st.caption(f"{len(uploaded_files)} file(s) selected.")
    if st.button("Process selected PDFs", type="primary"):
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        processed_files = 0
        total_chunks = 0
        errors = []
        progress = st.progress(0, text="Starting PDF processing...")
        for file_index, uploaded_file in enumerate(uploaded_files):
            try:
                file_bytes = uploaded_file.getvalue()
                file_hash = hashlib.sha256(file_bytes).hexdigest()
                reader = PdfReader(BytesIO(file_bytes))
                chunks, metadatas = [], []
                for page_number, page in enumerate(reader.pages, start=1):
                    page_text = page.extract_text() or ""
                    if not page_text.strip():
                        continue
                    for chunk_index, chunk in enumerate(splitter.split_text(page_text)):
                        chunks.append(chunk)
                        metadatas.append({
                            "user_id": user_id,
                            "source": uploaded_file.name,
                            "page": page_number,
                            "chunk_number": len(chunks) - 1,
                            "file_hash": file_hash,
                        })
                if not chunks:
                    errors.append(f"{uploaded_file.name}: no readable text was found.")
                    continue
                embeddings = model.encode(
                    chunks, convert_to_numpy=True, show_progress_bar=False
                ).tolist()
                ids = [
                    f"{user_id}_{file_hash[:20]}_chunk_{i}"
                    for i in range(len(chunks))
                ]
                collection.upsert(
                    ids=ids,
                    documents=chunks,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
                processed_files += 1
                total_chunks += len(chunks)
            except Exception as exc:
                errors.append(f"{uploaded_file.name}: {exc}")
            progress.progress(
                (file_index + 1) / len(uploaded_files),
                text=f"Processed {file_index + 1} of {len(uploaded_files)} files",
            )
        st.session_state.processed_files = processed_files
        st.session_state.total_chunks = total_chunks
        st.session_state.processing_errors = errors
        if processed_files:
            st.success(f"Successfully processed {processed_files} PDF(s), creating {total_chunks} chunks.")
        for error in errors:
            st.warning(error)
        st.rerun()

if st.session_state.processing_errors:
    with st.expander("Processing details"):
        for error in st.session_state.processing_errors:
            st.write("• " + error)

st.divider()
st.markdown("### Ask your documents")
current_user_data = get_user_documents()
user_documents = current_user_data.get("documents") or []
user_metadatas = current_user_data.get("metadatas") or []
user_ids = current_user_data.get("ids") or []

if not user_documents:
    st.info("Upload and process at least one PDF to start asking questions.")
else:
    st.caption(f"{len(get_user_document_names())} PDF(s) · {len(user_documents)} searchable document chunks")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your uploaded PDFs...")
if question:
    if not user_documents:
        st.warning("Please upload and process a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        if len(st.session_state.messages) == 1:
            st.session_state.conversation_title = question[:60]
        with st.chat_message("user"):
            st.markdown(question)

        assistant_response = ""
        with st.chat_message("assistant"):
            with st.spinner("Searching your documents and preparing an answer..."):
                try:
                    search_queries = [question]
                    lower_question = question.lower()
                    if "skill" in lower_question:
                        search_queries.append(
                            question + " technical skills programming languages frontend backend databases cloud tools"
                        )
                    if any(word in lower_question for word in ["project", "projects", "developed", "built"]):
                        search_queries.append(
                            question + " project title description technologies tools frameworks implementation"
                        )

                    query_embeddings = model.encode(
                        search_queries, convert_to_numpy=True
                    ).tolist()
                    semantic_results = collection.query(
                        query_embeddings=query_embeddings,
                        n_results=min(8, len(user_documents)),
                        where={"user_id": user_id},
                        include=["documents", "metadatas", "distances"],
                    )

                    rrf_scores, chunk_data = {}, {}
                    rrf_constant = 60
                    for result_ids, result_docs, result_metas in zip(
                        semantic_results["ids"],
                        semantic_results["documents"],
                        semantic_results["metadatas"],
                    ):
                        for rank, (chunk_id, document, metadata) in enumerate(
                            zip(result_ids, result_docs, result_metas), start=1
                        ):
                            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (rrf_constant + rank)
                            chunk_data[chunk_id] = (document, metadata)

                    keyword_indices = keyword_search(question, user_documents, top_k=5)
                    for rank, index in enumerate(keyword_indices, start=1):
                        chunk_id = user_ids[index]
                        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (rrf_constant + rank)
                        chunk_data[chunk_id] = (user_documents[index], user_metadatas[index])

                    ranked_ids = sorted(
                        rrf_scores, key=lambda chunk_id: rrf_scores[chunk_id], reverse=True
                    )[:8]
                    retrieved_docs = [chunk_data[cid][0] for cid in ranked_ids]
                    retrieved_metas = [chunk_data[cid][1] for cid in ranked_ids]

                    if not retrieved_docs:
                        assistant_response = "I don't know based on the provided documents. No relevant document chunks were found."
                    else:
                        context = "\n\n".join(
                            f"Source: {meta.get('source', 'Unknown')}, Page: {meta.get('page', 'Unknown')}\n{doc}"
                            for doc, meta in zip(retrieved_docs, retrieved_metas)
                        )
                        prompt = f"""
You are an intelligent document question-answering assistant.
Answer the user's question using the provided document context.
- Read all relevant context carefully and combine related information when useful.
- Give a clear, simple, accurate answer.
- Do not invent facts or citations.
- If the answer is absent, say: "I don't know based on the provided documents."
- You may add general explanation only when clearly labelled as additional explanation.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

                        response = generate_gemini_answer(prompt)
                        answer = (response.text or "").strip()
                        assistant_response = answer or "The model did not return an answer."

                        citations = []
                        seen = set()

                        for meta in retrieved_metas:
                            item = (
                                meta.get("source", "Unknown"),
                                meta.get("page", "Unknown")
                            )

                            if item not in seen:
                                seen.add(item)
                                citations.append(
                                    f"- **{item[0]}** — Page {item[1]}"
                                )

                        if citations:
                            assistant_response += (
                                "\n\n### Sources\n" + "\n".join(citations)
                            )

                        with st.expander("View retrieved document passages"):
                            for idx, (doc, meta) in enumerate(zip(retrieved_docs, retrieved_metas), start=1):
                                st.markdown(f"**Passage {idx} · {meta.get('source', 'Unknown')} · Page {meta.get('page', 'Unknown')}**")
                                st.write(doc)
                                if idx != len(retrieved_docs):
                                    st.divider()

                    st.markdown(assistant_response)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": assistant_response}
                    )
                    persist_messages()
                    search_collection.insert_one({
                        "user_id": user_id,
                        "question": question,
                        "conversation_id": st.session_state.conversation_id,
                        "created_at": datetime.now(timezone.utc),
                    })
                except Exception as exc:
                    assistant_response = "I couldn't complete that request. Please check your configuration and try again."
                    st.error(assistant_response)
                    # Keep technical details out of the user-facing page.
                    print(f"DocuMind error: {exc}")
                    st.session_state.messages.append(
                        {"role": "assistant", "content": assistant_response}
                    )
                    persist_messages()

st.markdown(
    '<div class="dm-muted" style="text-align:center; padding:2rem 0 1rem;">DocuMind AI · Intelligent document question answering</div>',
    unsafe_allow_html=True,
)
