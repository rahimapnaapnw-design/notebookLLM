"""
NEON NOTEBOOK AI - a NotebookLM-style app
UI: Streamlit | AI: Google Gemini API

Features
--------
Sources   : PDF / TXT / MD files, website links, YouTube links, pasted text
            (turn each source on/off, preview it, remove it)
Overview  : auto "notebook guide" = summary + key topics + suggested questions
Chat      : answers grounded in your sources, with numbered citations
Studio    : Summary, Briefing doc, Study guide, FAQ, Timeline, Quiz (interactive),
            Flashcards, Mind map, Audio overview (podcast script + voice),
            Video report (for YouTube sources)
Notes     : save any answer or output as a note, write your own notes, download them
Settings  : output language (English / Hindi / Urdu / Hinglish), detail level,
            automatic Gemini model fallback
"""

import io
import json
import os
import re

import requests
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Neon Notebook AI", page_icon="📓", layout="wide")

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

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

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

.stButton > button, .stDownloadButton > button {
    font-family: 'Orbitron', sans-serif;
    font-weight: 700;
    color: var(--neon-cyan);
    background: transparent;
    border: 2px solid var(--neon-cyan);
    border-radius: 12px;
    box-shadow: 0 0 10px var(--neon-cyan), inset 0 0 10px rgba(0, 240, 255, 0.25);
    transition: all 0.25s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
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

.stTextInput input, .stTextArea textarea, .stChatInput textarea {
    background: rgba(10, 10, 35, 0.85) !important;
    color: #fff !important;
    border: 1px solid var(--neon-purple) !important;
    border-radius: 10px !important;
    box-shadow: 0 0 8px rgba(157, 77, 255, 0.5);
}
.stTextInput input:focus, .stTextArea textarea:focus, .stChatInput textarea:focus {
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
    '<div class="neon-sub">Sources • Chat • Studio • Notes — answers only from your sources</div>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
DEFAULT_STATE = {
    "sources": [],        # list of source dicts
    "next_id": 1,
    "messages": [],       # chat history
    "notes": [],          # saved notes
    "outputs": {},        # Studio outputs
    "output_order": [],
    "guide": None,        # notebook guide (summary, topics, questions)
    "last_model": None,
}
for _k, _v in DEFAULT_STATE.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ----------------------------------------------------------------------------
# Gemini helpers (with automatic model fallback)
# ----------------------------------------------------------------------------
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

JSON_CONFIG = types.GenerateContentConfig(response_mime_type="application/json")

GROUNDING = (
    "Use ONLY the information in the provided sources. "
    "If the sources do not contain the answer, say so clearly. Never invent facts."
)

LANG_CODES = {"English": "en", "Hindi": "hi", "Urdu": "ur", "Hinglish": "hi"}


def generate(client, model, contents, config=None):
    """
    Call Gemini. Tries the chosen model first, then every other model in
    GEMINI_MODELS, so a retired or busy model never breaks the app.
    """
    order = [model] + [m for m in GEMINI_MODELS if m != model]
    errors = []
    for name in order:
        try:
            response = client.models.generate_content(
                model=name, contents=contents, config=config
            )
            if response.text:
                st.session_state.last_model = name
                return response.text
            errors.append(f"{name}: empty response")
        except Exception as e:
            message = str(e)
            lowered = message.lower()
            if "api key" in lowered or "api_key" in lowered or "permission_denied" in lowered:
                raise Exception(
                    "Your Gemini API key looks invalid. Check it at https://aistudio.google.com/apikey"
                )
            errors.append(f"{name}: {message[:120]}")
    raise Exception("All Gemini models failed:\n" + "\n".join(errors))


def style_note():
    """Instructions about language and answer length, taken from the sidebar."""
    language = st.session_state.get("language", "English")
    detail = st.session_state.get("detail", "Balanced")
    lang_rule = {
        "English": "Respond in English.",
        "Hindi": "Respond in Hindi (Devanagari script).",
        "Urdu": "Respond in Urdu.",
        "Hinglish": "Respond in Hinglish (Hindi written with English letters).",
    }[language]
    detail_rule = {
        "Short": "Keep the answer short and to the point.",
        "Balanced": "Give a clear answer of moderate length.",
        "Detailed": "Give a thorough, detailed answer.",
    }[detail]
    return f"{lang_rule} {detail_rule}"


def parse_json(text):
    """Turn Gemini's JSON text into Python data (removes ``` fences if present)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    return json.loads(text)


# ----------------------------------------------------------------------------
# Source readers
# ----------------------------------------------------------------------------
def read_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    segments = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            segments.append((f"page {i}", text))
    return segments


def read_text_file(uploaded_file):
    text = uploaded_file.read().decode("utf-8", errors="ignore")
    return [("text", text)] if text.strip() else []


def read_website(url):
    """Download a web page and return (title, segments)."""
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    lines = [
        el.get_text(" ", strip=True)
        for el in soup.find_all(["h1", "h2", "h3", "p", "li"])
    ]
    text = "\n".join(line for line in lines if line)
    return title[:80], ([("web page", text)] if text.strip() else [])


# ---- YouTube ---------------------------------------------------------------
def extract_video_id(url):
    match = re.search(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})", url)
    return match.group(1) if match else None


def get_video_meta(url):
    """Title and channel name using YouTube's public oEmbed endpoint (no key needed)."""
    try:
        r = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": url, "format": "json"},
            timeout=10,
        )
        if r.ok:
            data = r.json()
            return data.get("title", ""), data.get("author_name", "")
    except Exception:
        pass
    return "", ""


def fmt_time(seconds):
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fetch_transcript(video_id):
    """Return [(start_seconds, text), ...] using youtube-transcript-api."""
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    if hasattr(api, "fetch"):  # version 1.x
        try:
            fetched = api.fetch(video_id, languages=["en", "hi", "ur"])
        except Exception:
            fetched = next(iter(api.list(video_id))).fetch()  # any available language
        return [(float(s.start), s.text) for s in fetched]
    data = YouTubeTranscriptApi.get_transcript(video_id)  # older versions
    return [(float(d["start"]), d["text"]) for d in data]


def group_transcript(snippets, window=60):
    """Join transcript lines into ~1 minute blocks labelled with a timestamp."""
    segments, current, start = [], [], 0.0
    for t, text in snippets:
        if not current:
            start = t
        current.append(text)
        if t - start >= window:
            segments.append((fmt_time(start), " ".join(current)))
            current = []
    if current:
        segments.append((fmt_time(start), " ".join(current)))
    return segments


def load_youtube(client, model, url):
    """
    Returns (name, segments, extra_info).
    1) Try the video's transcript/captions.
    2) If that fails (no captions, or YouTube blocks the server), let Gemini
       watch the video directly from the link.
    """
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError("This does not look like a valid YouTube link.")

    title, author = get_video_meta(url)
    name = title or f"YouTube video {video_id}"

    try:
        segments = group_transcript(fetch_transcript(video_id))
        method = "captions/transcript"
    except Exception:
        if client is None:
            raise Exception(
                "Could not read the transcript. Add your Gemini API key in the sidebar "
                "so Gemini can watch the video instead."
            )
        contents = types.Content(
            parts=[
                types.Part(file_data=types.FileData(file_uri=url)),
                types.Part(
                    text=(
                        "Write a detailed, accurate transcript-style text of everything said "
                        "and shown in this video. Start every paragraph with a timestamp like "
                        "[mm:ss]. Do not add commentary."
                    )
                ),
            ]
        )
        text = generate(client, model, contents)
        segments = []
        for para in re.split(r"\n\s*\n", text):
            if not para.strip():
                continue
            m = re.match(r"\s*\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?", para)
            segments.append((m.group(1) if m else "video", para.strip()))
        method = "Gemini video understanding"

    if not segments:
        raise Exception("No text could be extracted from this video.")
    return name[:80], segments, {"url": url, "author": author, "method": method}


# ----------------------------------------------------------------------------
# Source management
# ----------------------------------------------------------------------------
def add_source(name, stype, segments, **extra):
    """Add a source to the notebook. Returns False if it already exists."""
    if not segments:
        raise ValueError("No readable text found in this source.")
    for s in st.session_state.sources:
        if s["name"] == name and s["type"] == stype:
            return False
    st.session_state.sources.append(
        {
            "id": st.session_state.next_id,
            "name": name,
            "type": stype,
            "segments": segments,
            "active": True,
            **extra,
        }
    )
    st.session_state.next_id += 1
    st.session_state.guide = None  # notebook changed -> guide must be regenerated
    return True


def active_sources():
    return [s for s in st.session_state.sources if s["active"]]


def split_into_chunks(text, size=1000, overlap=200):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def select_context(question, top_k=8, full_limit=30000):
    """
    Pick the source text to send with a question.
    - Small notebooks: send everything (best answers).
    - Big notebooks: send only the chunks most similar to the question (TF-IDF).
    """
    segments = [
        {"source": s["name"], "label": label, "text": text}
        for s in active_sources()
        for label, text in s["segments"]
    ]
    if sum(len(x["text"]) for x in segments) <= full_limit:
        return segments

    chunks = [
        {"source": x["source"], "label": x["label"], "text": piece}
        for x in segments
        for piece in split_into_chunks(x["text"])
    ]
    # token pattern splits on spaces/punctuation, so Hindi/Urdu text works too
    vectorizer = TfidfVectorizer(token_pattern=r"[^\s\.,;:!?()\[\]\"']+")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    scores = cosine_similarity(vectorizer.transform([question]), matrix).flatten()
    best = [i for i in scores.argsort()[::-1][:top_k] if scores[i] > 0]
    return [chunks[i] for i in best] or chunks[:top_k]


def get_full_text(limit=150000):
    """All active sources as one text (used by Studio tools)."""
    parts = []
    for s in active_sources():
        body = "\n".join(f"[{label}] {text}" for label, text in s["segments"])
        parts.append(f"=== SOURCE: {s['name']} ({s['type']}) ===\n{body}")
    return "\n\n".join(parts)[:limit]


# ----------------------------------------------------------------------------
# AI tasks
# ----------------------------------------------------------------------------
def answer_question(client, model, question, context_chunks, history):
    context = "\n\n".join(
        f"[{i}] ({c['source']} - {c['label']})\n{c['text']}"
        for i, c in enumerate(context_chunks, start=1)
    )
    chat_history = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    prompt = f"""You are a research assistant like Google NotebookLM. {GROUNDING}
Cite the sources inline with their numbers, like [1] or [2]. {style_note()}

SOURCES:
{context}

CONVERSATION SO FAR:
{chat_history}

QUESTION: {question}
"""
    return generate(client, model, prompt)


def make_guide(client, model):
    prompt = f"""{GROUNDING} {style_note()}
Study the sources and return ONLY JSON in this exact shape:
{{"summary": "a clear summary in 5-8 sentences",
  "key_topics": ["topic 1", "topic 2", "... up to 8 topics"],
  "suggested_questions": ["question 1", "question 2", "question 3", "question 4", "question 5"]}}

SOURCES:
{get_full_text()}
"""
    return parse_json(generate(client, model, prompt, JSON_CONFIG))


# ---- Studio tools ------------------------------------------------------------
STUDIO = {
    "summary": {
        "label": "📝 Summary",
        "kind": "md",
        "instruction": "Write a concise summary: one overview paragraph, then 6-8 bullet points with the most important facts.",
    },
    "briefing": {
        "label": "📄 Briefing doc",
        "kind": "md",
        "instruction": "Create a briefing document with: a title, an executive summary, key findings (bullets), important details, and a conclusion.",
    },
    "study_guide": {
        "label": "📖 Study guide",
        "kind": "md",
        "instruction": "Create a study guide with: key concepts, a glossary of important terms, 6 short-answer questions WITH answers, and 3 essay questions.",
    },
    "faq": {
        "label": "❔ FAQ",
        "kind": "md",
        "instruction": "Create a FAQ with 8-10 likely questions and clear answers.",
    },
    "timeline": {
        "label": "🕒 Timeline",
        "kind": "md",
        "instruction": "Create a chronological timeline of events or steps mentioned (with dates or timestamps when available), followed by a short list of the main people/entities involved.",
    },
    "quiz": {
        "label": "🧪 Quiz",
        "kind": "quiz",
        "instruction": (
            "Create a 6-question multiple-choice quiz. Return ONLY JSON: a list of objects like "
            '{"question": "...", "options": ["A", "B", "C", "D"], "answer_index": 0, "explanation": "..."}'
        ),
    },
    "flashcards": {
        "label": "🗂️ Flashcards",
        "kind": "flashcards",
        "instruction": (
            "Create 10 flashcards. Return ONLY JSON: a list of objects like "
            '{"front": "question or term", "back": "answer or definition"}'
        ),
    },
    "mindmap": {
        "label": "🧠 Mind map",
        "kind": "mindmap",
        "instruction": (
            "Create a mind map of the main ideas (max 3 levels deep, max 5 children per node). "
            'Return ONLY JSON like {"title": "Main topic", "children": [{"title": "Idea", "children": []}]}'
        ),
    },
    "audio": {
        "label": "🎙️ Audio overview",
        "kind": "audio",
        "instruction": (
            "Write a lively podcast conversation between two hosts, 'Host A' and 'Host B', "
            "explaining the sources in a fun, easy way. Write 16-22 lines. Every line must look like "
            "'Host A: ...' or 'Host B: ...' with short spoken sentences and no stage directions."
        ),
    },
    "video": {
        "label": "🎬 Video report",
        "kind": "md",
        "instruction": (
            "The sources include YouTube video(s). Write a video report with these sections: "
            "1) Video overview (title, creator, what it is about); 2) Detailed summary; "
            "3) Chapter-by-chapter timeline with timestamps; 4) Key points and takeaways; "
            "5) Background and history of the topic as explained in the video; 6) Who should watch it. "
            "Finish with a short section called 'Extra background (general knowledge, not from the video)' "
            "and clearly say it is not verified by the sources."
        ),
    },
}


def run_studio(client, model, key):
    spec = STUDIO[key]
    video_info = ""
    for s in active_sources():
        if s["type"] == "youtube":
            video_info += f"VIDEO: {s['name']} | Channel: {s.get('author') or 'unknown'} | {s.get('url')}\n"
    prompt = (
        f"{GROUNDING} {style_note()}\n\nTASK: {spec['instruction']}\n\n"
        f"{video_info}\nSOURCES:\n{get_full_text()}"
    )
    kind = spec["kind"]
    config = JSON_CONFIG if kind in ("quiz", "flashcards", "mindmap") else None
    content = generate(client, model, prompt, config)
    st.session_state.outputs[key] = {"label": spec["label"], "kind": kind, "content": content}
    if key not in st.session_state.output_order:
        st.session_state.output_order.append(key)


def tree_to_dot(tree):
    """Convert the mind-map JSON tree into Graphviz DOT code."""
    lines = [
        "digraph G {",
        "rankdir=LR;",
        'bgcolor="transparent";',
        'node [shape=box, style="rounded,filled", fillcolor="#1a1a3a", fontcolor="white", color="#00f0ff"];',
        'edge [color="#ff2bd6"];',
    ]
    counter = [0]

    def esc(text):
        return str(text).replace("\\", "").replace('"', "'")

    def walk(node, parent=None):
        counter[0] += 1
        node_id = f"n{counter[0]}"
        lines.append(f'{node_id} [label="{esc(node.get("title", ""))}"];')
        if parent:
            lines.append(f"{parent} -> {node_id};")
        for child in node.get("children", []):
            walk(child, node_id)

    walk(tree)
    lines.append("}")
    return "\n".join(lines)


def make_audio(script, lang_code):
    """Turn the podcast script into speech (two hosts = two different accents)."""
    from gtts import gTTS

    out = io.BytesIO()
    voices = {}
    count = 0
    for line in script.splitlines():
        if ":" not in line:
            continue
        speaker, _, speech = line.partition(":")
        speaker = re.sub(r"[*_#]", "", speaker).strip().lower()
        speech = re.sub(r"[*_#]", "", speech).strip()
        if not speech or count >= 30:
            continue
        if speaker not in voices:
            voices[speaker] = "com" if len(voices) % 2 == 0 else "co.uk"
        gTTS(text=speech, lang=lang_code, tld=voices[speaker]).write_to_fp(out)
        count += 1
    return out.getvalue()


# ----------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------
def save_note(title, content):
    st.session_state.notes.append({"title": title, "content": content})


def render_quiz(content, key):
    try:
        quiz = parse_json(content)
        if isinstance(quiz, dict):
            quiz = quiz.get("questions", [])
        answers = []
        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            answers.append(
                st.radio(
                    "Choose one:",
                    q["options"],
                    index=None,
                    key=f"quiz_{key}_{i}",
                    label_visibility="collapsed",
                )
            )
        if st.button("✅ Check answers", key=f"check_{key}"):
            score = 0
            for i, q in enumerate(quiz):
                correct = q["options"][q["answer_index"]]
                if answers[i] == correct:
                    score += 1
                    st.success(f"Q{i + 1}: Correct! {q.get('explanation', '')}")
                else:
                    st.error(f"Q{i + 1}: Correct answer: {correct}. {q.get('explanation', '')}")
            st.markdown(f"### 🏆 Score: {score}/{len(quiz)}")
    except Exception:
        st.warning("Could not display the quiz nicely. Showing raw text:")
        st.code(content)


def render_flashcards(content):
    try:
        cards = parse_json(content)
        if isinstance(cards, dict):
            cards = cards.get("flashcards", [])
        for i, card in enumerate(cards, start=1):
            with st.expander(f"Card {i}: {card['front']}"):
                st.write(card["back"])
    except Exception:
        st.warning("Could not display the flashcards nicely. Showing raw text:")
        st.code(content)


def render_mindmap(content):
    try:
        tree = parse_json(content)
        st.graphviz_chart(tree_to_dot(tree), use_container_width=True)
    except Exception:
        st.warning("Could not draw the mind map. Showing raw text:")
        st.code(content)


def render_output(key, item):
    kind, content = item["kind"], item["content"]
    if kind == "quiz":
        render_quiz(content, key)
    elif kind == "flashcards":
        render_flashcards(content)
    elif kind == "mindmap":
        render_mindmap(content)
    elif kind == "audio":
        st.markdown(content)
        if st.button("🔊 Generate audio (takes a minute)", key=f"audio_{key}"):
            with st.spinner("Recording the podcast..."):
                try:
                    audio = make_audio(content, LANG_CODES[st.session_state.get("language", "English")])
                    st.session_state[f"audio_bytes_{key}"] = audio
                except Exception as e:
                    st.error(f"Audio failed: {e}")
        if st.session_state.get(f"audio_bytes_{key}"):
            st.audio(st.session_state[f"audio_bytes_{key}"], format="audio/mp3")
    else:
        st.markdown(content)

    col1, col2 = st.columns(2)
    is_json = kind in ("quiz", "flashcards", "mindmap")
    col1.download_button(
        "⬇️ Download",
        data=content,
        file_name=f"{key}.{'json' if is_json else 'md'}",
        key=f"dl_{key}",
    )
    if col2.button("📌 Save to notes", key=f"note_{key}"):
        save_note(item["label"], content)
        st.toast("Saved to notes")


# ----------------------------------------------------------------------------
# Sidebar: settings
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    # Key order: Streamlit secrets (Advanced settings) -> environment variable -> manual input
    try:
        default_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        default_key = os.getenv("GEMINI_API_KEY", "")

    api_key = st.text_input(
        "Gemini API key",
        type="password",
        value=default_key,
        help="Get a free key at https://aistudio.google.com/apikey",
    )
    if default_key:
        st.caption("🔐 API key loaded from secure settings")

    model = st.selectbox(
        "Gemini model",
        GEMINI_MODELS,
        index=0,
        help="If this model fails, the app automatically tries the others.",
    )
    if st.session_state.get("last_model"):
        st.caption(f"✅ Last answer from: {st.session_state.last_model}")

    st.selectbox("Answer language", list(LANG_CODES.keys()), key="language")
    st.select_slider("Answer detail", ["Short", "Balanced", "Detailed"], value="Balanced", key="detail")

    st.divider()
    st.caption(
        f"📚 {len(st.session_state.sources)} source(s), "
        f"{len(active_sources())} active • 📝 {len(st.session_state.notes)} note(s)"
    )
    if st.button("🗑️ Reset notebook"):
        for _k, _v in DEFAULT_STATE.items():
            st.session_state[_k] = _v if not isinstance(_v, (list, dict)) else type(_v)()
        st.rerun()

client = genai.Client(api_key=api_key) if api_key else None

# ----------------------------------------------------------------------------
# Main tabs
# ----------------------------------------------------------------------------
tab_sources, tab_overview, tab_chat, tab_studio, tab_notes = st.tabs(
    ["📚 Sources", "🧭 Overview", "💬 Chat", "🎛️ Studio", "📝 Notes"]
)

# ============================== SOURCES TAB ===================================
with tab_sources:
    st.subheader("Add sources")
    t_files, t_web, t_yt, t_paste = st.tabs(["📂 Files", "🌐 Website", "▶️ YouTube", "📋 Paste text"])

    with t_files:
        files = st.file_uploader(
            "Upload PDF, TXT or MD files", type=["pdf", "txt", "md"], accept_multiple_files=True
        )
        if st.button("➕ Add files", type="primary"):
            if not files:
                st.warning("Please choose at least one file.")
            for f in files or []:
                try:
                    segs = read_pdf(f) if f.name.lower().endswith(".pdf") else read_text_file(f)
                    stype = "pdf" if f.name.lower().endswith(".pdf") else "text"
                    if add_source(f.name, stype, segs):
                        st.success(f"Added {f.name}")
                    else:
                        st.info(f"{f.name} is already in the notebook.")
                except Exception as e:
                    st.error(f"{f.name}: {e} (scanned PDFs are not supported)")

    with t_web:
        web_url = st.text_input("Website link", placeholder="https://example.com/article")
        if st.button("➕ Add website", type="primary"):
            if not web_url.startswith("http"):
                st.warning("Enter a full link starting with http:// or https://")
            else:
                with st.spinner("Reading the website..."):
                    try:
                        title, segs = read_website(web_url)
                        if add_source(title, "web", segs, url=web_url):
                            st.success(f"Added: {title}")
                        else:
                            st.info("This website is already in the notebook.")
                    except Exception as e:
                        st.error(f"Could not read the website: {e}")

    with t_yt:
        yt_url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...")
        st.caption(
            "The app reads the video's captions. If captions are missing or blocked, "
            "Gemini watches the video from the link (needs your API key; public videos only)."
        )
        if st.button("➕ Add YouTube video", type="primary"):
            if not yt_url.strip():
                st.warning("Paste a YouTube link first.")
            else:
                with st.spinner("Reading the video (this can take a minute)..."):
                    try:
                        name, segs, extra = load_youtube(client, model, yt_url.strip())
                        if add_source(name, "youtube", segs, **extra):
                            st.success(f"Added: {name} (via {extra['method']})")
                        else:
                            st.info("This video is already in the notebook.")
                    except Exception as e:
                        st.error(f"Could not add the video: {e}")

    with t_paste:
        paste_title = st.text_input("Title for this text", value="Pasted text")
        paste_body = st.text_area("Paste text here (video description, notes, article...)", height=160)
        if st.button("➕ Add text", type="primary"):
            if not paste_body.strip():
                st.warning("Paste some text first.")
            else:
                add_source(paste_title.strip() or "Pasted text", "paste", [("text", paste_body)])
                st.success("Added!")

    st.divider()
    st.subheader("Your sources")
    if not st.session_state.sources:
        st.info("No sources yet. Add a file, website, YouTube video or text above.")

    ICONS = {"pdf": "📕", "text": "📄", "web": "🌐", "youtube": "▶️", "paste": "📋"}
    for s in list(st.session_state.sources):
        c1, c2, c3 = st.columns([0.08, 0.77, 0.15])
        was_active = s["active"]
        s["active"] = c1.checkbox("on", value=s["active"], key=f"active_{s['id']}", label_visibility="collapsed")
        if s["active"] != was_active:
            st.session_state.guide = None
        chars = sum(len(t) for _, t in s["segments"])
        c2.markdown(f"{ICONS.get(s['type'], '📄')} **{s['name']}** — {chars:,} characters")
        if c3.button("Remove", key=f"remove_{s['id']}"):
            st.session_state.sources.remove(s)
            st.session_state.guide = None
            st.rerun()
        with st.expander("Preview"):
            if s["type"] == "youtube":
                st.caption(f"Channel: {s.get('author') or 'unknown'} • read via {s.get('method')}")
                st.markdown(f"[Open on YouTube]({s.get('url')})")
            preview = "\n\n".join(f"[{label}] {text}" for label, text in s["segments"])
            st.text(preview[:2500] + ("..." if len(preview) > 2500 else ""))

# ============================== OVERVIEW TAB ==================================
with tab_overview:
    if not active_sources():
        st.info("Add and activate at least one source first.")
    elif client is None:
        st.info("👈 Enter your Gemini API key in the sidebar.")
    else:
        if st.button("✨ Generate notebook guide", type="primary"):
            with st.spinner("Studying your sources..."):
                try:
                    st.session_state.guide = make_guide(client, model)
                except Exception as e:
                    st.error(f"Error: {e}")
        guide = st.session_state.guide
        if guide:
            st.markdown("### Summary")
            st.write(guide.get("summary", ""))
            st.markdown("### Key topics")
            st.markdown(" • ".join(f"`{t}`" for t in guide.get("key_topics", [])))
            st.markdown("### Suggested questions")
            for q in guide.get("suggested_questions", []):
                st.markdown(f"- {q}")
            st.caption("Tip: click these questions in the Chat tab.")

# ============================== CHAT TAB ======================================
with tab_chat:
    if not active_sources():
        st.info("Add and activate at least one source in the Sources tab.")
    elif client is None:
        st.info("👈 Enter your Gemini API key in the sidebar.")
    else:
        clicked = None
        guide = st.session_state.guide
        if guide and guide.get("suggested_questions"):
            st.caption("💡 Suggested questions")
            for i, q in enumerate(guide["suggested_questions"]):
                if st.button(q, key=f"suggest_{i}"):
                    clicked = q

        for idx, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    if msg.get("citations"):
                        with st.expander("📎 Sources used"):
                            for i, c in enumerate(msg["citations"], start=1):
                                st.markdown(f"**[{i}]** {c['source']} — {c['label']}")
                                st.caption(c["text"][:300] + "...")
                    if st.button("📌 Save to notes", key=f"save_msg_{idx}"):
                        save_note("Chat answer", msg["content"])
                        st.toast("Saved to notes")

        question = st.chat_input("Ask a question about your sources...") or clicked
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.spinner("Thinking..."):
                try:
                    context = select_context(question)
                    answer = answer_question(
                        client, model, question, context, st.session_state.messages[:-1]
                    )
                except Exception as e:
                    context, answer = [], f"Error: {e}"
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "citations": context}
            )
            st.rerun()

        if st.session_state.messages and st.button("🧹 Clear chat"):
            st.session_state.messages = []
            st.rerun()

# ============================== STUDIO TAB ====================================
with tab_studio:
    if not active_sources():
        st.info("Add and activate at least one source in the Sources tab.")
    elif client is None:
        st.info("👈 Enter your Gemini API key in the sidebar.")
    else:
        st.write("Create something new from all your active sources:")
        has_video = any(s["type"] == "youtube" for s in active_sources())
        keys = [k for k in STUDIO if k != "video" or has_video]
        cols = st.columns(4)
        for i, key in enumerate(keys):
            if cols[i % 4].button(STUDIO[key]["label"], key=f"studio_{key}", use_container_width=True):
                with st.spinner(f"Creating {STUDIO[key]['label']}..."):
                    try:
                        run_studio(client, model, key)
                    except Exception as e:
                        st.error(f"Error: {e}")

        st.divider()
        if not st.session_state.output_order:
            st.caption("Your creations will appear here.")
        for key in reversed(st.session_state.output_order):
            item = st.session_state.outputs[key]
            with st.expander(item["label"], expanded=(key == st.session_state.output_order[-1])):
                render_output(key, item)

# ============================== NOTES TAB =====================================
with tab_notes:
    st.subheader("Write a note")
    note_title = st.text_input("Note title", key="note_title_input")
    note_body = st.text_area("Note", height=120, key="note_body_input")
    if st.button("➕ Add note", type="primary"):
        if note_body.strip():
            save_note(note_title.strip() or "My note", note_body)
            st.success("Note added!")
        else:
            st.warning("Write something first.")

    st.divider()
    st.subheader("Saved notes")
    if not st.session_state.notes:
        st.info("No notes yet. Save chat answers or Studio creations here.")
    for i, note in enumerate(list(st.session_state.notes)):
        with st.expander(f"📌 {note['title']}"):
            st.markdown(note["content"])
            if st.button("Delete", key=f"del_note_{i}"):
                st.session_state.notes.pop(i)
                st.rerun()

    if st.session_state.notes:
        all_notes = "\n\n---\n\n".join(
            f"# {n['title']}\n\n{n['content']}" for n in st.session_state.notes
        )
        st.download_button("⬇️ Download all notes", data=all_notes, file_name="notes.md")
