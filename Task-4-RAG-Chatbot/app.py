import hashlib
import os
import tempfile
import threading
from datetime import date
from pathlib import Path

import streamlit as st
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Groq retires models regularly. Change the model here, or with the GROQ_MODEL setting.
DEFAULT_MODEL = "openai/gpt-oss-20b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SAMPLE_INDEX = Path(__file__).resolve().parent / "faiss_index_store"

# The licence asks for this credit
SAMPLE_NOTE = (
    "You are chatting with a sample document: *Hands-On Python* by Dr. Andrew N. Harrington "
    "([CC BY-NC-SA 3.0 US](https://creativecommons.org/licenses/by-nc-sa/3.0/us/)). "
    "Upload a PDF in the sidebar to use your own."
)

MAX_FILE_MB = 20
MAX_PAGES = 300
MAX_QUESTION_LENGTH = 1000
REMEMBERED_QUESTIONS = 5


def get_setting(name, default=""):
    """Reads a setting from the environment (Hugging Face) or .streamlit/secrets.toml (your computer)."""
    value = os.environ.get(name)
    if not value:
        try:
            value = st.secrets.get(name)
        except Exception:  # There is no secrets file
            value = None
    return str(value or default).strip()


def get_limit(name, default):
    value = get_setting(name)
    return int(value) if value.isdigit() else default


# --- Reading the PDF ---


class PdfError(Exception):
    """A problem with the PDF that the user can understand."""


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def read_pdf(data):
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise PdfError(f"This PDF is too large. The limit is {MAX_FILE_MB} MB.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as file:
        file.write(data)
    try:
        pages = PyPDFLoader(file.name).load()
    except Exception as error:
        raise PdfError("This PDF could not be read. It may be damaged or protected with a password.") from error
    finally:
        os.remove(file.name)

    if len(pages) > MAX_PAGES:
        raise PdfError(f"This PDF has {len(pages)} pages. The limit is {MAX_PAGES}.")
    if not any(page.page_content.strip() for page in pages):
        raise PdfError("No text was found in this PDF. Scanned pages are pictures, so the app can't read them.")
    return pages


def build_index(data):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(read_pdf(data))
    return FAISS.from_documents(chunks, get_embeddings())


@st.cache_resource(show_spinner=False)
def load_sample_index():
    # Loading this format can run code, so only ever load the sample that comes with the app
    return FAISS.load_local(str(SAMPLE_INDEX), get_embeddings(), allow_dangerous_deserialization=True)


def page_numbers(documents):
    pages = {doc.metadata["page"] + 1 for doc in documents if isinstance(doc.metadata.get("page"), int)}
    return sorted(pages)


# --- Limits, so that visitors cannot use up the Groq key ---


class DailyLimit:
    """Counts everyone's questions together. The count starts again when the app restarts."""

    def __init__(self):
        self.lock = threading.Lock()
        self.day = None
        self.count = 0

    def take(self, limit):
        with self.lock:
            if self.day != date.today():
                self.day, self.count = date.today(), 0
            if self.count >= limit:
                return False
            self.count += 1
            return True


@st.cache_resource(show_spinner=False)
def get_daily_limit():
    return DailyLimit()


def limit_message():
    """Returns a message when a limit is reached. Otherwise counts this question."""
    asked = st.session_state.get("questions_asked", 0)
    if asked >= get_limit("QUESTIONS_PER_VISIT", 20):
        return "You have reached the question limit for this visit. Thank you for trying the app!"
    if not get_daily_limit().take(get_limit("QUESTIONS_PER_DAY", 200)):
        return "The app has reached its question limit for today. Please come back tomorrow."
    st.session_state.questions_asked = asked + 1
    return None


# --- Answering ---


def new_memory():
    # The chain also returns the source pages, so the memory must know which part is the answer
    return ConversationBufferWindowMemory(
        k=REMEMBERED_QUESTIONS, memory_key="chat_history", output_key="answer", return_messages=True
    )


def answer_question(question, api_key):
    llm = ChatGroq(
        model=get_setting("GROQ_MODEL", DEFAULT_MODEL), api_key=api_key, temperature=0, timeout=60, max_retries=1
    )
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=st.session_state.vector_db.as_retriever(),
        memory=st.session_state.memory,
        return_source_documents=True,
    )
    result = chain.invoke({"question": question})
    return result["answer"], page_numbers(result["source_documents"])


def friendly_error(error):
    status = getattr(error, "status_code", None)
    if status in (401, 403):
        return "The Groq API key was not accepted. The owner of this app needs to check it."
    if status == 404 or "decommissioned" in str(error):
        return "The AI model is not available any more. The owner of this app needs to set a new GROQ_MODEL."
    if status == 429:
        return "The AI service is busy or its limit was reached. Please wait a minute and try again."
    return "The AI service did not answer. Please try again."


# --- Page ---


def clear_chat():
    st.session_state.messages = []
    st.session_state.memory = new_memory()


def start_chat(source, vector_db):
    """A new document starts a new chat, so answers never mix two documents."""
    st.session_state.source = source
    st.session_state.vector_db = vector_db
    clear_chat()


def choose_document(uploaded_file):
    if uploaded_file is not None:
        data = uploaded_file.getvalue()
        # Compare the content, not the name, so that a changed file is read again
        source = hashlib.sha256(data).hexdigest()
        if st.session_state.get("source") != source:
            start_chat(source, None)
            st.session_state.pdf_error = None
            try:
                with st.spinner("Reading the document..."):
                    st.session_state.vector_db = build_index(data)
            except PdfError as error:
                st.session_state.pdf_error = str(error)
    elif st.session_state.get("source") != "sample":
        with st.spinner("Loading..."):
            start_chat("sample", load_sample_index() if SAMPLE_INDEX.is_dir() else None)
        st.session_state.pdf_error = None


def show_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("pages"):
            st.caption(("Looked at page " if len(message["pages"]) == 1 else "Looked at pages ") + ", ".join(map(str, message["pages"])))


STYLE = """
<style>
[data-testid="stFileUploaderDropzone"] { border: 2px dashed #2575fc; border-radius: 10px; }
.stButton > button {
    background-image: linear-gradient(to right, #6a11cb 0%, #2575fc 100%);
    color: white; border: none; border-radius: 20px; font-weight: bold;
}
</style>
"""


def main():
    st.set_page_config(page_title="PDF Chat Assistant", page_icon="🤖", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)

    api_key = get_setting("GROQ_API_KEY")
    if not api_key:
        st.error("🔑 The Groq API key is missing. Add GROQ_API_KEY to the Space secrets or .streamlit/secrets.toml.")
        st.stop()

    with st.sidebar:
        st.title("Your document")
        uploaded_file = st.file_uploader("Upload a PDF to chat with", type="pdf")
        st.caption(
            f"Up to {MAX_FILE_MB} MB and {MAX_PAGES} pages. Parts of your PDF are sent to Groq to write the "
            "answers, so don't upload private documents."
        )
        if st.button("Clear chat history"):
            clear_chat()

    st.title("🤖 PDF Chat Assistant")
    choose_document(uploaded_file)

    if st.session_state.pdf_error:
        st.error(st.session_state.pdf_error)
        return
    if st.session_state.vector_db is None:
        st.info("Upload a PDF in the sidebar to start.")
        return
    if st.session_state.source == "sample":
        st.info(SAMPLE_NOTE)
    else:
        st.write("Ask anything about your document.")

    for message in st.session_state.messages:
        show_message(message)

    question = st.chat_input("Ask a question about the PDF...", max_chars=MAX_QUESTION_LENGTH)
    if not question or not question.strip():
        return

    show_message({"role": "user", "content": question})
    message = limit_message()
    if message:
        st.warning(message)
        return
    try:
        with st.spinner("Thinking..."):
            answer, pages = answer_question(question, api_key)
    except Exception as error:
        print(f"Question failed: {error!r}")  # Goes to the log, not to the visitor
        st.error(friendly_error(error))
        return

    reply = {"role": "assistant", "content": answer, "pages": pages}
    show_message(reply)
    st.session_state.messages += [{"role": "user", "content": question}, reply]


if __name__ == "__main__":
    main()
