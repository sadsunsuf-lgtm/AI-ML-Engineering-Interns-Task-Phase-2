"""Run with: pytest test_app.py (no API key or internet needed)."""
import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from langchain_core.embeddings import Embeddings
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

import app

APP = str(Path(__file__).with_name("app.py"))


class WordEmbeddings(Embeddings):
    """A stand-in for the search model: texts that share words are close."""

    def embed_query(self, text):
        vector = [0.0] * 384
        for word in text.lower().split():
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1.0
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def make_pdf(*pages, password=None):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(600, 800)
        if text:
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
            content = DecodedStreamObject()
            content.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode())
            page[NameObject("/Contents")] = writer._add_object(content)
    if password:
        writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.fixture
def run(monkeypatch):
    """Runs the page with stand-ins for the search model, the upload box and the AI."""
    st.cache_resource.clear()
    state = SimpleNamespace(upload=None, prompts=[], error=None)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr("langchain_huggingface.HuggingFaceEmbeddings", lambda **_: WordEmbeddings())
    monkeypatch.setattr(st, "file_uploader", lambda *_, **__: state.upload)

    def reply(self, messages, *_, **__):
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        if state.error:
            raise state.error
        state.prompts.append("\n".join(str(message.content) for message in messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"Answer {len(state.prompts)}"))])

    monkeypatch.setattr("langchain_groq.ChatGroq._generate", reply)
    state.upload_pdf = lambda data: setattr(state, "upload", SimpleNamespace(name="file.pdf", getvalue=lambda: data))
    state.page = AppTest.from_file(APP, default_timeout=60)
    return state


def texts(page):
    return [message.markdown[0].value for message in page.chat_message]


def test_asks_for_the_key(run, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    assert "key is missing" in run.page.run().error[0].value


def test_answers_with_the_right_text_and_page(run):
    run.upload_pdf(make_pdf("Cats like fish", "The secret colour is purple"))
    page = run.page.run()
    page.chat_input[0].set_value("What is the secret colour?").run()
    assert not page.exception
    assert "The secret colour is purple" in run.prompts[0]
    assert texts(page) == ["What is the secret colour?", "Answer 1"]
    assert "2" in page.chat_message[1].caption[0].value


def test_remembers_the_chat_and_can_clear_it(run):
    run.upload_pdf(make_pdf("The secret colour is purple"))
    page = run.page.run()
    page.chat_input[0].set_value("First question").run()
    page.chat_input[0].set_value("Why?").run()
    assert "First question" in run.prompts[1]
    page.button[0].click().run()
    assert texts(page) == []
    page.chat_input[0].set_value("Again").run()
    assert "First question" not in run.prompts[-1]


def test_reads_a_changed_file_with_the_same_name_and_starts_a_new_chat(run):
    run.upload_pdf(make_pdf("The colour is purple"))
    page = run.page.run()
    page.chat_input[0].set_value("What colour?").run()
    run.upload_pdf(make_pdf("The colour is green"))
    page.run()
    assert texts(page) == []
    page.chat_input[0].set_value("What colour?").run()
    assert "green" in run.prompts[-1] and "purple" not in run.prompts[-1]


@pytest.mark.parametrize("data, message", [
    (make_pdf(""), "No text was found"),
    (b"not a pdf", "could not be read"),
    (make_pdf("secret", password="x"), "could not be read"),
    (make_pdf(*["x"] * (app.MAX_PAGES + 1)), "The limit is"),
    (b"0" * (app.MAX_FILE_MB * 1024 * 1024 + 1), "too large"),
])
def test_explains_a_pdf_it_cannot_use(run, data, message):
    run.upload_pdf(data)
    page = run.page.run()
    assert not page.exception
    assert message in page.error[0].value
    # The page can be redrawn, and a good file works afterwards
    assert message in page.run().error[0].value
    run.upload_pdf(make_pdf("Hello there"))
    assert not page.run().error


def test_shows_the_sample_without_an_upload(run):
    page = run.page.run()
    assert not page.exception
    assert "sample document" in page.info[0].value
    page.chat_input[0].set_value("What is a list?").run()
    assert texts(page)[-1] == "Answer 1"


def test_stops_at_the_limits(run, monkeypatch):
    monkeypatch.setenv("QUESTIONS_PER_VISIT", "1")
    run.upload_pdf(make_pdf("Hello there"))
    page = run.page.run()
    page.chat_input[0].set_value("One").run()
    page.chat_input[0].set_value("Two").run()
    assert "limit for this visit" in page.warning[0].value
    assert len(run.prompts) == 1

    monkeypatch.setenv("QUESTIONS_PER_DAY", "1")
    other = AppTest.from_file(APP, default_timeout=60).run()
    other.chat_input[0].set_value("Three").run()
    assert "limit for today" in other.warning[0].value


@pytest.mark.parametrize("status, text, message", [
    (401, "bad", "key was not accepted"),
    (400, "model_decommissioned", "not available any more"),
    (429, "slow down", "wait a minute"),
    (None, "secret detail", "did not answer"),
])
def test_explains_ai_errors_without_details(run, status, text, message):
    run.upload_pdf(make_pdf("Hello there"))
    page = run.page.run()
    run.error = RuntimeError(text)
    run.error.status_code = status
    page.chat_input[0].set_value("Hi").run()
    assert not page.exception
    assert message in page.error[0].value and "secret detail" not in page.error[0].value
