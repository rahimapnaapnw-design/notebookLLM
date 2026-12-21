# 📓 Neon Notebook AI (a NotebookLM-style app)

Add your sources (files, websites, YouTube videos, pasted text) and chat with them. The AI answers **only from your sources** and shows numbered citations. It can also create study material from them.

**Tech stack:** Python, Streamlit (UI), Google Gemini API (AI), scikit-learn (search), pypdf, BeautifulSoup, youtube-transcript-api, gTTS

## Features

| Area | What it does |
|------|--------------|
| Sources | PDF / TXT / MD files, website links, YouTube links, pasted text. Turn sources on/off, preview, remove. |
| Overview | Auto "notebook guide": summary, key topics, suggested questions. |
| Chat | Answers grounded in your sources with citations ([1], [2]...), chat memory, save answers to notes. |
| Studio | Summary, Briefing doc, Study guide, FAQ, Timeline, Quiz (interactive), Flashcards, Mind map, Audio overview (podcast script + voice), Video report. |
| Notes | Write your own notes, save outputs, download all notes. |
| Settings | Answer language (English / Hindi / Urdu / Hinglish), answer detail, automatic Gemini model fallback. |

## How YouTube links work

1. The app reads the video's captions (transcript) and splits them into 1-minute blocks with timestamps.
2. If captions are missing or YouTube blocks the request, Gemini "watches" the video directly from the link (public videos only, needs your API key).
3. The video title and channel are read from YouTube's public oEmbed endpoint.
4. In **Studio -> Video report** you get: overview, detailed summary, timestamped timeline, key points, background of the topic, and who should watch it.

## Setup (step by step)

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

1. Get a free key at https://aistudio.google.com/apikey and paste it in the sidebar.
2. Open the **Sources** tab and add a file, website, YouTube link or text.
3. Use the **Overview**, **Chat**, **Studio** and **Notes** tabs.

### Keep the API key safe

- On Streamlit Community Cloud: Advanced settings -> Secrets:
  ```toml
  GEMINI_API_KEY = "your-key-here"
  ```
- Locally: put the same line in `.streamlit/secrets.toml` and add that file to `.gitignore`.
- Never upload your key to GitHub.

## Project files

| File | Purpose |
|------|---------|
| `app.py` | The whole app |
| `requirements.txt` | Python libraries |
| `README.md` | This documentation |

## Limitations

- Scanned/image-only PDFs are not supported (no OCR).
- Private videos, or videos with no captions that Gemini cannot access, cannot be read.
- The upload date and description of a YouTube video are not available without the YouTube Data API; paste the description in the "Paste text" tab if you need it.
- Audio overview uses Google Text-to-Speech (needs internet) with two accents, not real conversational voices.
- Notebooks are kept in the browser session only and are lost on refresh.
