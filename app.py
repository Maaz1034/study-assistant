# Study Assistant: chat with text, voice or a PDF, powered by Groq or a local model
import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st
from pypdf import PdfReader

from llm import MAX_DOC_CHARS, chat
from transcribe import transcribe_audio

st.set_page_config(page_title="Study Assistant", page_icon="🎓")
st.title("🎓 Study Assistant")
st.caption("Type, speak, or upload a PDF, then keep chatting about it.")

# Values that must survive between reruns of the script
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_audio" not in st.session_state:
    st.session_state.last_audio = None

new_text = None  # the user's new message for this run (typed, spoken or a button)

# ---------------- Sidebar: settings and inputs ----------------
with st.sidebar:
    st.header("Settings")
    provider = st.radio("AI model", ["Groq", "Local (Ollama)"])

    api_key = os.environ.get("GROQ_API_KEY", "")
    if provider == "Groq" and not api_key:
        api_key = st.text_input("Groq API key", type="password")

    st.header("📄 PDF")
    pdf = st.file_uploader("Upload study material", type=["pdf"])
    document = ""
    if pdf is not None:
        reader = PdfReader(pdf)
        document = "\n".join(page.extract_text() or "" for page in reader.pages)
        if not document.strip():
            st.warning("No text found in this PDF (it may be scanned images).")
        elif len(document) > MAX_DOC_CHARS:
            st.warning(f"Long PDF: only the first {MAX_DOC_CHARS} characters are used.")

        st.caption("Quick actions")
        if st.button("📝 Notes from PDF"):
            new_text = "Make organised study notes from the uploaded material."
        if st.button("❓ Quiz from PDF"):
            new_text = "Make a quiz from the uploaded material."
        if st.button("📖 Explain PDF"):
            new_text = "Explain the uploaded material step by step."

    st.header("🎙️ Voice")
    audio = st.audio_input("Record a message", sample_rate=16000)
    if audio is not None:
        audio_bytes = audio.getvalue()
        audio_id = hashlib.md5(audio_bytes).hexdigest()

        # Process each recording only once, not on every rerun
        if audio_id != st.session_state.last_audio:
            st.session_state.last_audio = audio_id
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp:
                temp.write(audio_bytes)
                temp_path = temp.name
            with st.spinner("Listening..."):
                new_text = transcribe_audio(temp_path)
            Path(temp_path).unlink(missing_ok=True)

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- Main area: the conversation ----------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

typed = st.chat_input("Ask anything...")
if typed:
    new_text = typed

if new_text:
    st.session_state.messages.append({"role": "user", "content": new_text})
    with st.chat_message("user"):
        st.markdown(new_text)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = chat(st.session_state.messages, provider, api_key, document)
            except Exception as error:
                answer = None
                st.error(f"Could not get an answer: {error}")

        if answer:
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        else:
            # Remove the unanswered message so the history stays clean
            st.session_state.messages.pop()