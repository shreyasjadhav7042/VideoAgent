# 🎥 VideoAgent

An AI-powered app that watches videos so you don't have to. Paste a YouTube link or upload a local video, and VideoAgent gives you a summary, key points, key questions, and answers to anything you ask about the video.

Built for last-minute exam revision, interview prep, and long videos you can't sit through.

## ✨ Features

- 🔗 **YouTube URL or local video**: use either as input
- 📝 **Summary**: a clear overview of the video
- 🔑 **Key points**: the main takeaways
- ❓ **Key questions**: questions to test your understanding
- 💬 **Q&A chat**: ask anything about the video and get answers grounded in its content (RAG)
- 🔒 **Local transcription**: Whisper runs on your machine

## 🧠 How It Works

```
Video (YouTube URL / local file)
        ↓
   yt-dlp (fetch audio/video)
        ↓
   Whisper (local transcription)
        ↓
   Chunking + Gemini embeddings
        ↓
   ChromaDB (vector store)
        ↓
   Retrieval + Gemini (summary, key points, Q&A)
        ↓
   Streamlit UI
```

RAG (Retrieval-Augmented Generation) means answers are built from the most relevant parts of the video's transcript instead of the model guessing.

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| UI | Streamlit |
| Chat model | Google Gemini |
| Embeddings | Google Gemini |
| Vector store | ChromaDB |
| Video fetching | yt-dlp |
| Transcription | Whisper (local) |
| Language | Python |

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- [FFmpeg](https://ffmpeg.org/download.html) installed and added to PATH
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### Installation

```bash
git clone https://github.com/<your-username>/VideoAgent.git
cd VideoAgent
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_api_key_here
```

### Run

```bash
streamlit run app.py
```

Then open the local URL shown in your terminal (usually http://localhost:8501).

## 📖 Usage

1. Paste a YouTube URL or upload a local video file.
2. Wait for transcription and indexing to finish.
3. View the summary, key points, and key questions.
4. Ask your own questions in the chat
