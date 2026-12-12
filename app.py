"""
AI Video Assistant: Streamlit UI
Run with:  streamlit run app.py
Single file, no extra config needed. All styling is done in CSS below.
"""
import html
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

st.set_page_config(
    page_title="Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="auto",
)

# ============================================================================
# Styling (forces a clean light look without needing a config.toml)
# ============================================================================
TEAL = "#0F6B63"
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700;800&display=swap');

    :root {{ color-scheme: light; }}
    .stApp {{ background: #F6F8F7; color: #14231F; }}
    [data-testid="stSidebar"] {{ background: #E8EEEC; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    #MainMenu, footer {{ visibility: hidden; }}

    .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, h1, h2, h3, h4,
    button, input, textarea, label, [data-baseweb="tab"] {{
        font-family: 'Figtree', system-ui, sans-serif;
    }}
    .stApp, .stApp p, .stApp li, .stApp label, .stApp span,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ color: #14231F; }}
    .block-container {{ padding-top: 2rem; max-width: 1280px; }}

    /* inputs */
    .stTextInput input, .stTextArea textarea {{
        background: #FFFFFF; color: #14231F; border: 1px solid #C5D2CE; border-radius: 10px;
    }}
    [data-testid="stFileUploaderDropzone"] {{ background: #FFFFFF; border: 1.5px dashed #B3C3BE; border-radius: 12px; }}
    [data-testid="stChatInput"] textarea {{ background: #FFFFFF; color: #14231F; }}
    [data-testid="stForm"] {{ background: #FFFFFF; border: 1px solid #D9E2DF; border-radius: 14px; padding: 1.1rem; }}

    /* buttons */
    button[kind="primary"], button[kind="primaryFormSubmit"],
    button[data-testid^="stBaseButton-primary"] {{
        background: {TEAL}; border: 1px solid {TEAL}; color: #FFFFFF; border-radius: 10px; font-weight: 600;
    }}
    button[kind="primary"] *, button[kind="primaryFormSubmit"] *,
    button[data-testid^="stBaseButton-primary"] * {{ color: #FFFFFF; }}
    button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover,
    button[data-testid^="stBaseButton-primary"]:hover {{ background: #0B5750; border-color: #0B5750; }}
    button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {{
        background: #FFFFFF; color: #14231F; border: 1px solid #C5D2CE; border-radius: 10px;
    }}
    [data-testid="stSidebar"] .stButton button,
    [data-testid="stSidebar"] .stDownloadButton button {{ width: 100%; }}

    /* tabs */
    .stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
    .stTabs [aria-selected="true"] {{ color: {TEAL}; }}
    .stTabs [data-baseweb="tab-highlight"] {{ background-color: {TEAL}; }}
    .stTabs [data-baseweb="tab-panel"] {{ padding-top: 1.1rem; }}

    /* metrics + chat */
    div[data-testid="stMetric"] {{ background: #FFFFFF; border: 1px solid #D9E2DF; border-radius: 12px; padding: .75rem 1rem; }}
    div[data-testid="stMetricValue"] {{ font-weight: 700; }}
    [data-testid="stChatMessage"] {{ background: #FFFFFF; border: 1px solid #E1E8E5; border-radius: 12px; }}

    /* custom blocks */
    .hero h1 {{ font-size: 2.1rem; line-height: 1.2; font-weight: 800; margin: 0; letter-spacing: -.01em; }}
    .hero .src {{ color: #5B6B66; font-size: .9rem; margin-top: .45rem; word-break: break-all; }}
    .landing {{ max-width: 760px; margin: 2.5rem auto 1.2rem auto; }}
    .landing h1 {{ font-size: 2.6rem; font-weight: 800; line-height: 1.12; letter-spacing: -.02em; margin: 0 0 .7rem 0; }}
    .landing p {{ color: #44544F; font-size: 1.05rem; max-width: 56ch; margin: 0 0 1.4rem 0; }}
    .transcript p {{ line-height: 1.75; max-width: 75ch; margin: 0 0 1rem 0; }}
    mark {{ background: #FFE08A; color: #14231F; padding: 0 .15em; border-radius: 3px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# State: a small "library" so you can analyze several videos and switch
# ============================================================================
st.session_state.setdefault("library", {})   # id -> entry dict
st.session_state.setdefault("active", None)
st.session_state.setdefault("pending_q", None)

STEPS = 8


# ============================================================================
# Pipeline (same steps and order as your CLI version)
# ============================================================================
def run_pipeline(source: str, label: str) -> dict:
    started = time.time()
    bar = st.progress(0.0)
    done = {"n": 0}

    def step(text, fn, *args):
        t0 = time.time()
        bar.progress(done["n"] / STEPS, text=text)
        out = fn(*args)
        done["n"] += 1
        bar.progress(done["n"] / STEPS, text=text)
        st.write(f"✓ {text.rstrip('.…')} ({time.time() - t0:.0f}s)")
        return out

    chunks = step("Preparing audio…", process_input, source)
    transcript = step("Transcribing speech…", transcribe_all, chunks)
    title = step("Writing a title…", generate_title, transcript)
    summary = step("Summarizing…", summarize, transcript)
    actions = step("Finding action items…", extract_action_items, transcript)
    decisions = step("Finding key decisions…", extract_key_decisions, transcript)
    questions = step("Finding open questions…", extract_questions, transcript)
    rag_chain = step("Indexing for Q&A…", build_rag_chain, transcript)

    return {
        "id": uuid.uuid4().hex[:8],
        "label": label,
        "title": str(title).strip().strip('"').strip("'"),
        "transcript": str(transcript),
        "summary": summary,
        "action_items": actions,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
        "history": [],
        "words": len(str(transcript).split()),
        "seconds": time.time() - started,
    }


def analyze(payload):
    kind, data, label = payload
    tmp_path = None
    try:
        if kind == "file":
            suffix = Path(data.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(data.getbuffer())
                tmp_path = tmp.name
            source = tmp_path
        else:
            source = data

        with st.status("Analyzing. Long videos can take a few minutes.", expanded=True) as status:
            try:
                entry = run_pipeline(source, label)
            except Exception as e:
                status.update(label="Analysis failed", state="error", expanded=True)
                st.error(f"{type(e).__name__}: {e}")
                st.caption("Check the link or file, your API keys in .env, and that ffmpeg is installed.")
                return False
            status.update(label="Analysis complete", state="complete", expanded=False)
        st.session_state["library"][entry["id"]] = entry
        st.session_state["active"] = entry["id"]
        return True
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# ============================================================================
# Helpers
# ============================================================================
BULLET = re.compile(r"^\s*(?:[-*•‣▪]|\d+[.)])\s+")


def to_items(value):
    """Turn a list or a bulleted/numbered string into a clean list of items."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    lines = [l for l in str(value).splitlines() if l.strip()]
    return [BULLET.sub("", l).strip() for l in lines if BULLET.match(l)]


def render_items(value, empty_text, checklist_key=None):
    items = to_items(value)
    if not items:
        raw = str(value).strip() if value is not None else ""
        st.markdown(raw) if raw else st.info(empty_text)
        return
    if checklist_key:
        checked = 0
        for i, item in enumerate(items):
            if st.checkbox(item, key=f"{checklist_key}_{i}"):
                checked += 1
        st.caption(f"{checked} of {len(items)} done")
    else:
        st.markdown("\n".join(f"- {it}" for it in items))


def as_markdown(value):
    items = to_items(value)
    if items:
        return "\n".join(f"- {it}" for it in items)
    return str(value).strip() or "_None found._"


def build_report(e):
    return (
        f"# {e['title']}\n\nSource: {e['label']}\n\n"
        f"## Summary\n\n{as_markdown(e['summary'])}\n\n"
        f"## Action items\n\n{as_markdown(e['action_items'])}\n\n"
        f"## Key decisions\n\n{as_markdown(e['key_decisions'])}\n\n"
        f"## Open questions\n\n{as_markdown(e['open_questions'])}\n"
    )


def render_transcript(text, query):
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not query:
        paras = [" ".join(sentences[i:i + 5]) for i in range(0, len(sentences), 5)]
        st.markdown(
            "<div class='transcript'>" + "".join(f"<p>{html.escape(p)}</p>" for p in paras) + "</div>",
            unsafe_allow_html=True,
        )
        return
    hits = [s for s in sentences if query.lower() in s.lower()]
    st.caption(f"{len(hits)} matching sentence{'s' if len(hits) != 1 else ''}")
    pattern = re.compile(re.escape(html.escape(query)), re.IGNORECASE)
    body = "".join(
        f"<p>{pattern.sub(lambda m: f'<mark>{m.group(0)}</mark>', html.escape(s))}</p>" for s in hits
    )
    st.markdown(f"<div class='transcript'>{body}</div>", unsafe_allow_html=True)


def source_form(prefix):
    """Link/upload form. Returns (kind, data, label) when submitted, else None."""
    kind = st.radio(
        "Source",
        ["YouTube link", "Upload file"],
        horizontal=True,
        label_visibility="collapsed",
        key=f"{prefix}_kind",
    )
    with st.form(f"{prefix}_form", border=False if prefix == "side" else True):
        url, upload = "", None
        if kind == "YouTube link":
            url = st.text_input(
                "YouTube URL",
                placeholder="https://www.youtube.com/watch?v=…",
                label_visibility="collapsed",
            ).strip()
        else:
            upload = st.file_uploader(
                "Video or audio file",
                type=["mp4", "mkv", "mov", "avi", "webm", "mp3", "wav", "m4a"],
                label_visibility="collapsed",
            )
        submitted = st.form_submit_button("Analyze video", type="primary")

    if not submitted:
        return None
    if kind == "YouTube link":
        if not url:
            st.warning("Paste a YouTube link first.")
            return None
        return ("url", url, url)
    if upload is None:
        st.warning("Choose a file first.")
        return None
    return ("file", upload, upload.name)


def queue_question(q):
    st.session_state["pending_q"] = q


def delete_entry(entry_id):
    lib = st.session_state["library"]
    lib.pop(entry_id, None)
    st.session_state["active"] = next(iter(lib), None)


# ============================================================================
# Sidebar
# ============================================================================
payload = None
library = st.session_state["library"]

with st.sidebar:
    st.markdown("### 🎬 Video Assistant")
    if not library:
        st.caption("Summaries, to-dos and a chat for any video.")
    else:
        ids = list(library)
        current = st.session_state["active"] if st.session_state["active"] in library else ids[-1]
        chosen = st.radio(
            "Your videos",
            ids,
            index=ids.index(current),
            format_func=lambda i: (library[i]["title"][:42] + "…") if len(library[i]["title"]) > 42 else library[i]["title"],
        )
        st.session_state["active"] = chosen

        with st.expander("Analyze another video"):
            payload = source_form("side")

        st.divider()
        entry = library[chosen]
        st.download_button("Download report (.md)", build_report(entry), "video_report.md", "text/markdown")
        st.download_button("Download transcript (.txt)", entry["transcript"], "transcript.txt", "text/plain")
        st.button("Remove this video", on_click=delete_entry, args=(chosen,))


# ============================================================================
# Main
# ============================================================================
slot = st.container()   # progress and errors appear here, above the results

if not library:
    with slot:
        st.markdown(
            """
            <div class="landing">
              <h1>Ask your videos anything.</h1>
              <p>Paste a YouTube link or upload a recording. You get a summary, action items,
              decisions and open questions, then a chat that answers from what was actually said.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _, mid, _ = st.columns([1, 6, 1])
        with mid:
            payload = source_form("main") or payload

if payload:
    with slot:
        if analyze(payload):
            st.rerun()

if not library:
    st.stop()

entry = library[st.session_state["active"] if st.session_state["active"] in library else next(iter(library))]
eid = entry["id"]

# Header
st.markdown(
    f"""
    <div class="hero">
      <h1>{html.escape(entry['title'])}</h1>
      <div class="src">{html.escape(entry['label'])}</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Transcript", f"{entry['words']:,} words")
m2.metric("Reading time", f"{max(1, round(entry['words'] / 220))} min")
m3.metric("Action items", len(to_items(entry["action_items"])))
m4.metric("Processed in", f"{entry['seconds']:.0f} s")
st.write("")

left, right = st.columns([3, 2], gap="large")

with left:
    t_sum, t_act, t_dec, t_q, t_tr = st.tabs(
        ["Summary", "Action items", "Key decisions", "Open questions", "Transcript"]
    )
    with t_sum:
        render_items(entry["summary"], "No summary was generated.")
    with t_act:
        render_items(entry["action_items"], "No action items were found in this video.", checklist_key=f"act_{eid}")
    with t_dec:
        render_items(entry["key_decisions"], "No key decisions were found in this video.")
    with t_q:
        render_items(entry["open_questions"], "No open questions were found in this video.")
    with t_tr:
        query = st.text_input("Search transcript", placeholder="Search for a word or phrase", key=f"q_{eid}").strip()
        render_transcript(entry["transcript"], query)

with right:
    head, clear = st.columns([3, 1])
    head.subheader("Ask the video")
    if entry["history"]:
        clear.button("Clear", key=f"clr_{eid}", on_click=lambda: entry["history"].clear())

    box = st.container(height=540, border=True)
    with box:
        if not entry["history"]:
            st.caption("Answers come from the transcript. Try one of these:")
            for s in (
                "What are the main takeaways?",
                "Who is speaking, and what is their role?",
                "What should I do after watching this?",
            ):
                st.button(s, on_click=queue_question, args=(s,), key=f"sug_{eid}_{s}")
        for msg in entry["history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    question = st.chat_input("Ask about the video", key=f"chat_{eid}") or st.session_state.pop("pending_q", None)
    if question:
        entry["history"].append({"role": "user", "content": question})
        with box:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Searching the transcript…"):
                    try:
                        answer = str(ask_question(entry["rag_chain"], question))
                    except Exception as e:
                        answer = f"Couldn't answer that: {e}"
                st.markdown(answer)
        entry["history"].append({"role": "assistant", "content": answer})