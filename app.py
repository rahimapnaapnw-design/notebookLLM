"""
Mini NotebookLM clone
UI: Streamlit | AI: Google Gemini API | Retrieval: TF-IDF (scikit-learn)

Flow:
1. User uploads PDF / TXT / MD files  (the "sources")
2. We extract the text and split it into small chunks
3. When the user asks a question, we find the most relevant chunks
4. We send ONLY those chunks + the question to Gemini
5. Gemini answers using the sources, and we show the citations
"""

import os

import streamlit as st
from google import genai
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(page_title="My Notebook AI", page_icon="📓", layout="wide")

# ----------------------------------------------------------------------------
# 🌈 NEON THEME (custom CSS)
# ----------------------------------------------------------------------------
NEON_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@400;500;600&display=swap');

:root {
    --neon-pink: #ff2bd6;
    --neon-cyan: #00f0ff;
    --neon-purple: #9d4dff;
    --neon-green: #39ff14;
    --bg-dark: #0a0a1a;
    --bg-card: rgba(20, 20, 50, 0.65);
}

/* ---------- Background: dark with a slowly moving glow ---------- */
.stApp {
    background:
        radial-gradient(circle at 15% 20%, rgba(157, 77, 255, 0.25), transparent 40%),
        radial-gradient(circle at 85% 80%, rgba(0, 240, 255, 0.20), transparent 40%),
        radial-gradient(circle at 50% 50%, rgba(255, 43, 214, 0.10), transparent 50%),
        var(--bg-dark);
    background-size: 200% 200%, 200% 200%, 100% 100%, 100% 100%;
    animation: bgShift 18s ease-in-out infinite alternate;
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.05rem;
}
@keyframes bgShift {
    0%   { background-position: 0% 0%, 100% 100%, 50% 50%, 0 0; }
    100% { background-position: 100% 100%, 0% 0%, 50% 50%, 0 0; }
}

/* ---------- Hide default Streamlit chrome ---------- */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

/* ---------- Glowing title ---------- */
.neon-title {
    font-family: 'Orbitron', sans-serif;
    font-weight: 900;
    font-size: 3rem;
    text-align: center;
    margin: 0.2rem 0 0 0;
    color: #fff;
    text-shadow:
        0 0 7px #fff,
        0 0 14px var(--neon-cyan),
        0 0 28px var(--neon-cyan),
        0 0 48px var(--neon-purple),
        0 0 80px var(--neon-pink);
    animation: flicker 4s infinite;
}
.neon-sub {
    text-align: center;
    color: var(--neon-cyan);
    letter-spacing: 3px;
    text-transform: uppercase;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
    text-shadow: 0 0 8px var(--neon-cyan);
}
@keyframes flicker {
    0%, 19%, 21%, 23%, 25%, 54%, 56%, 100% { opacity: 1; }
    20%, 24%, 55% { opacity: 0.75; }
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: rgba(8, 8, 28, 0.92);
    border-right: 2px solid var(--neon-purple);
    box-shadow: 4px 0 25px rgba(157, 77, 255, 0.45);
}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: 'Orbitron', sans-serif;
    color: var(--neon-cyan);
    text-shadow: 0 0 10px var(--neon-cyan);
}

/* ---------- Buttons ---------- */
.stButton > button {
    font-family: 'Orbitron', sans-serif;
    font-weight: 700;
    color: var(--neon-cyan);
    background: transparent;
    border: 2px solid var(--neon-cyan);
    border-radius: 12px;
    box-shadow: 0 0 10px var(--neon-cyan), inset 0 0 10px rgba(0, 240, 255, 0.25);
    transition: all 0.25s ease;
}
.stButton > button:hover {
    color: #000;
    background: var(--neon-cyan);
    box-shadow: 0 0 25px var(--neon-cyan), 0 0 55px var(--neon-cyan);
    transform: translateY(-2px) scale(1.03);
}
.stButton > button[kind="primary"] {
    color: #fff;
    border-color: var(--neon-pink);
    box-shadow: 0 0 12px var(--neon-pink), inset 0 0 12px rgba(255, 43, 214, 0.3);
}
.stButton > button[kind="primary"]:hover {
    background: var(--neon-pink);
    color: #fff;
    box-shadow: 0 0 28px var(--neon-pink), 0 0 60px var(--neon-pink);
}

/* ---------- Inputs & uploader ---------- */
.stTextInput input, .stChatInput textarea {
    background: rgba(10, 10, 35, 0.85) !important;
    color: #fff !important;
    border: 1px solid var(--neon-purple) !important;
    border-radius: 10px !important;
    box-shadow: 0 0 8px rgba(157, 77, 255, 0.5);
}
.stTextInput input:focus, .stChatInput textarea:focus {
    border-color: var(--neon-cyan) !important;
    box-shadow: 0 0 16px var(--neon-cyan) !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: rgba(10, 10, 35, 0.7);
    border: 2px dashed var(--neon-green);
    border-radius: 14px;
    box-shadow: 0 0 14px rgba(57, 255, 20, 0.35);
}
[data-testid="stChatInput"] {
    border-radius: 14px;
    box-shadow: 0 0 20px rgba(255, 43, 214, 0.45);
}

/* ---------- Chat bubbles ---------- */
[data-testid="stChatMessage"] {
    background: var(--bg-card);
    backdrop-filter: blur(8px);
    border-radius: 16px;
    border: 1px solid rgba(0, 240, 255, 0.35);
    box-shadow: 0 0 14px rgba(0, 240, 255, 0.25);
    margin-bottom: 0.8rem;
    animation: slideIn 0.4s ease;
}
@keyframes slideIn {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ---------- Tabs ---------- */
button[data-baseweb="tab"] {
    font-family: 'Orbitron', sans-serif;
    color: #b8b8ff;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--neon-pink);
    text-shadow: 0 0 10px var(--neon-pink);
}
div[data-baseweb="tab-highlight"] {
    background: var(--neon-pink) !important;
    box-shadow: 0 0 12px var(--neon-pink);
}

/* ---------- Expanders, alerts, misc ---------- */
[data-testid="stExpander"] {
    background: var(--bg-card);
    border: 1px solid var(--neon-purple);
    border-radius: 12px;
    box-shadow: 0 0 10px rgba(157, 77, 255, 0.4);
}
[data-testid="stAlert"] {
    background: var(--bg-card);
    border-radius: 12px;
    border: 1px solid var(--neon-cyan);
    box-shadow: 0 0 12px rgba(0, 240, 255, 0.35);
}
h1, h2, h3, h4, p, li, label, span, div { color: #e8e8ff; }
::-webkit-scrollbar { width: 10px; }
::-webkit-scrollbar-thumb {
    background: linear-gradient(var(--neon-pink), var(--neon-cyan));
    border-radius: 10px;
}
</style>
"""
st.markdown(NEON_CSS, unsafe_allow_html=True)

st.markdown('<h1 class="neon-title">📓 NEON NOTEBOOK AI</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="neon-sub">Upload • Ask • Learn — answers only from your sources</div>',
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def read_file(uploaded_file):
    """Return a list of (page_number, text) for one uploaded file."""
    name = uploaded_file.name.lower()
    pages = []

    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((i, text))
    else:  # .txt or .md
        text = uploaded_file.read().decode("utf-8", errors="ignore")
        if text.strip():
            pages.append((1, text))

    return pages


def split_into_chunks(text, size=1000, overlap=200):
    """Cut long text into overlapping pieces so search is more accurate."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_index(files):
    """Read all files, make chunks, and build the TF-IDF search index."""
    chunks = []
    for f in files:
        for page_no, page_text in read_file(f):
            for piece in split_into_chunks(page_text):
                chunks.append({"source": f.name, "page": page_no, "text": piece})

    if not chunks:
        return [], None, None

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    return chunks, vectorizer, matrix


def find_relevant_chunks(question, chunks, vectorizer, matrix, top_k=5):
    """Return the top_k chunks most similar to the question."""
    question_vec = vectorizer.transform([question])
    scores = cosine_similarity(question_vec, matrix).flatten()
    best = scores.argsort()[::-1][:top_k]
    return [chunks[i] for i in best if scores[i] > 0]


# All Gemini models the app can use (from Google's model list).
# If one fails (retired, overloaded, quota), the app automatically tries the next.
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-2.5-pro",
]


def ask_gemini(client, model, prompt):
    """
    Send a prompt to Gemini and return the text answer.
    Tries the chosen model first, then every other model in GEMINI_MODELS
    until one works, so a retired or busy model does not break the app.
    """
    order = [model] + [m for m in GEMINI_MODELS if m != model]
    errors = []

    for name in order:
        try:
            response = client.models.generate_content(model=name, contents=prompt)
            if response.text:
                st.session_state.last_model = name  # remember which model worked
                return response.text
            errors.append(f"{name}: empty response")
        except Exception as e:
            message = str(e)
            # A wrong API key will fail on every model, so stop right away.
            lowered = message.lower()
            if "api key" in lowered or "api_key" in lowered or "permission_denied" in lowered:
                raise Exception(
                    "Your Gemini API key looks invalid. Check it at https://aistudio.google.com/apikey"
                )
            errors.append(f"{name}: {message[:120]}")

    raise Exception("All Gemini models failed:\n" + "\n".join(errors))


def answer_question(client, model, question, relevant_chunks):
    """Build a grounded prompt and ask Gemini."""
    context = "\n\n".join(
        f"[Source {i}: {c['source']}, page {c['page']}]\n{c['text']}"
        for i, c in enumerate(relevant_chunks, start=1)
    )
    prompt = f"""You are a research assistant. Answer the question using ONLY the sources below.
If the answer is not in the sources, say "I could not find this in your sources."
Mention source numbers like [Source 1] when you use them.

SOURCES:
{context}

QUESTION: {question}
"""
    return ask_gemini(client, model, prompt)


def run_tool(client, model, chunks, instruction):
    """Run a whole-document task (summary, study guide, quiz)."""
    full_text = "\n\n".join(c["text"] for c in chunks)[:30000]  # keep prompt small
    prompt = f"""Using ONLY the source text below, {instruction}

SOURCE TEXT:
{full_text}
"""
    return ask_gemini(client, model, prompt)


# ----------------------------------------------------------------------------
# Sidebar: API key, model, file upload
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Setup")

    api_key = st.text_input(
        "Gemini API key",
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        help="Get a free key at https://aistudio.google.com/apikey",
    )
    model = st.selectbox(
        "Gemini model",
        GEMINI_MODELS,
        index=0,
        help="If this model fails, the app automatically tries the others.",
    )
    if st.session_state.get("last_model"):
        st.caption(f"✅ Last answer from: {st.session_state.last_model}")

    st.header("📂 Sources")
    files = st.file_uploader(
        "Upload PDF, TXT or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Process sources", type="primary"):
        if not files:
            st.warning("Please upload at least one file.")
        else:
            with st.spinner("Reading your documents..."):
                chunks, vectorizer, matrix = build_index(files)
            if not chunks:
                st.error("No readable text found (scanned PDFs are not supported).")
            else:
                st.session_state.chunks = chunks
                st.session_state.vectorizer = vectorizer
                st.session_state.matrix = matrix
                st.session_state.messages = []
                st.success(f"Ready! {len(files)} file(s), {len(chunks)} chunks.")


# ----------------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------------
if not api_key:
    st.info("👈 Enter your Gemini API key in the sidebar to begin.")
    st.stop()

if "chunks" not in st.session_state:
    st.info("👈 Upload your files and click **Process sources**.")
    st.stop()

client = genai.Client(api_key=api_key)

tab_chat, tab_tools = st.tabs(["💬 Chat", "🛠️ Study tools"])

# ---- Chat tab --------------------------------------------------------------
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # show past messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander("📎 Sources used"):
                    for i, c in enumerate(msg["citations"], start=1):
                        st.markdown(f"**Source {i}** - {c['source']} (page {c['page']})")
                        st.caption(c["text"][:300] + "...")

    question = st.chat_input("Ask a question about your sources...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    relevant = find_relevant_chunks(
                        question,
                        st.session_state.chunks,
                        st.session_state.vectorizer,
                        st.session_state.matrix,
                    )
                    if not relevant:
                        answer = "I could not find this in your sources."
                    else:
                        answer = answer_question(client, model, question, relevant)
                except Exception as e:
                    relevant, answer = [], f"Error: {e}"
            st.markdown(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "citations": relevant}
        )
        st.rerun()

# ---- Study tools tab -------------------------------------------------------
with tab_tools:
    st.write("Generate something from ALL your sources with one click.")
    col1, col2, col3 = st.columns(3)

    tools = {
        "📝 Summary": "write a clear summary with 5-8 bullet points.",
        "📖 Study guide": "create a study guide with key terms, main ideas and 5 review questions.",
        "❓ Quiz": "create a 5-question multiple-choice quiz. Give 4 options each and show the correct answer at the end.",
    }

    chosen = None
    for col, (label, instruction) in zip((col1, col2, col3), tools.items()):
        if col.button(label, use_container_width=True):
            chosen = instruction

    if chosen:
        with st.spinner("Generating..."):
            try:
                st.markdown(run_tool(client, model, st.session_state.chunks, chosen))
            except Exception as e:
                st.error(f"Error: {e}")
