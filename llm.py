# AI brain of the Study Assistant: talks to Groq (cloud) or Ollama (local) with chat memory
import ollama
from groq import Groq

GROQ_MODEL = "openai/gpt-oss-20b"   # same model used in the Study Buddy project
OLLAMA_MODEL = "qwen3.5:4b"         # local backup model
MAX_DOC_CHARS = 12000               # limit on PDF text sent to the model (avoids token-limit errors)

# Used when no PDF is uploaded: a general study helper
GENERAL_PROMPT = (
    "You are a friendly, expert study assistant for university students. "
    "Answer clearly and in detail: start with a short summary, then explain "
    "step by step in simple words, with headings and one or two real examples. "
    "When asked for notes, give organised bullet points. "
    "When asked for a quiz, write 5 multiple-choice questions with 4 options "
    "each and put the correct answers at the end. "
    "Reply in the same language the user writes in; if the user writes "
    "Roman Urdu, reply in Roman Urdu. Keep technical terms in English."
)

# Used when a PDF is uploaded: answer only from the document
DOCUMENT_PROMPT = (
    "You are a study assistant. The user uploaded a PDF. Answer ONLY from the "
    "PDF text given below. Do not add facts from your own knowledge. "
    "If the answer is not in the PDF, say clearly: 'This is not mentioned in "
    "the uploaded PDF.' "
    "When asked for notes or a quiz, build them only from the PDF content. "
    "Quiz format: 5 multiple-choice questions with 4 options each, correct "
    "answers at the end. "
    "Reply in the same language the user writes in; if the user writes "
    "Roman Urdu, reply in Roman Urdu. Keep technical terms in English."
)


def chat(messages, provider, api_key="", document=""):
    """Send the whole conversation to the chosen model and return its reply as text."""
    if document:
        # Strict mode: the model may use only the PDF text
        system_text = DOCUMENT_PROMPT + "\n\nPDF text:\n" + document[:MAX_DOC_CHARS]
    else:
        system_text = GENERAL_PROMPT

    # The system message goes first, then the full chat history
    full_messages = [{"role": "system", "content": system_text}] + messages

    if provider == "Groq":
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=full_messages,
        )
        return response.choices[0].message.content

    # Local model through Ollama
    response = ollama.chat(model=OLLAMA_MODEL, messages=full_messages, think=False)
    return response["message"]["content"]