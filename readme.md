# 📓 My Notebook AI (a mini NotebookLM clone)

Upload your documents (PDF, TXT, MD) and chat with them. The AI answers **only from your sources** and shows which parts it used. It can also generate a summary, study guide, and quiz.

**Tech stack:** Python, Streamlit (UI), Google Gemini API (AI), scikit-learn (search), pypdf (PDF reading)

## How it works

1. You upload files -> text is extracted.
2. Text is split into small chunks (1000 characters).
3. Your question is matched to the most similar chunks (TF-IDF search).
4. Those chunks + your question are sent to Gemini.
5. Gemini answers using only those chunks, and the app shows the citations.

This idea is called **RAG** (Retrieval-Augmented Generation).

## Setup (step by step)

### 1. Get a free Gemini API key
Go to https://aistudio.google.com/apikey and click **Create API key**.

### 2. Clone or download this project
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 3. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 4. Install the requirements
```bash
pip install -r requirements.txt
```

### 5. Run the app
```bash
streamlit run app.py
```
It opens in your browser at http://localhost:8501.

### 6. Use it
1. Paste your Gemini API key in the sidebar.
2. Upload one or more files.
3. Click **Process sources**.
4. Ask questions in the **Chat** tab, or use the **Study tools** tab.

> Tip: to avoid pasting the key every time, set an environment variable named `GEMINI_API_KEY`.
> **Never upload your API key to GitHub.**

## Upload your project to GitHub

```bash
git init
git add app.py requirements.txt README.md
git commit -m "Initial commit: Notebook AI"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

## Project files

| File | Purpose |
|------|---------|
| `app.py` | The whole app (UI + search + Gemini calls) |
| `requirements.txt` | Python libraries to install |
| `README.md` | This documentation |

## Limitations (good to mention in your assignment)

- Scanned/image-only PDFs are not supported (no OCR).
- Search uses keyword matching (TF-IDF), not meaning-based embeddings.
- Chat history is lost when you refresh the page.
- Study tools use only the first ~30,000 characters of your sources.

## Ideas for improvement

- Use Gemini embeddings for smarter search.
- Add website and YouTube link sources.
- Add an audio overview using text-to-speech.
- Save notebooks to a database.
- Deploy on Streamlit Community Cloud.

## If you get an error

- **Model not found:** change the model name in the sidebar (for example `gemini-2.5-flash`). Check current names at https://ai.google.dev/gemini-api/docs/models
- **API key error:** make sure the key is correct and has no spaces.
- **Quota / 429 error:** wait a minute (free tier has limits) and try again.
