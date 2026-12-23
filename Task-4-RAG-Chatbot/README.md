# Task 4: PDF chatbot

Upload a PDF and ask questions about it. The answers come from the text of your document, and the page shows which pages it looked at. Without an upload, you chat with a sample document.

Demo: [Hugging Face Space](https://huggingface.co/spaces/SanaNasir/agentic-rag-pdf)

## How it works

1. `pypdf` reads the PDF and the text is cut into overlapping parts.
2. A small model (`all-MiniLM-L6-v2`) turns each part into numbers, and FAISS finds the parts closest to your question.
3. A model on Groq writes the answer from those parts and your last 5 questions.

Built with Streamlit, LangChain, FAISS and Groq.

## Run it

You need Python 3.11 and a [Groq API key](https://console.groq.com/keys).

```bash
cd Task-4-RAG-Chatbot
python -m venv .venv
.venv\Scripts\activate        # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Create the file `.streamlit/secrets.toml`. Never commit it.

```toml
GROQ_API_KEY = "your-key"
```

```bash
streamlit run app.py
```

The first start downloads the search model (about 90 MB).

## Settings

Put these in `secrets.toml`, or in the Space settings on Hugging Face.

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | none | Needed for the answers |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | The Groq model. Groq retires models from time to time, see [its list](https://console.groq.com/docs/models) |
| `QUESTIONS_PER_VISIT` | 20 | Questions for one visitor in one visit |
| `QUESTIONS_PER_DAY` | 200 | Questions for all visitors together in a day |

The limits protect your Groq account on a public page. They start again when the app restarts.

## Limits

- PDFs up to 20 MB and 300 pages.
- Scanned PDFs without text can't be read. The app says so.
- Parts of the PDF are sent to Groq, so don't upload private documents.

## Test

```bash
pip install pytest
pytest test_app.py
```

The tests use stand-ins for Groq and the search model, so they need no key.

## Put it on Hugging Face

1. Upload `app.py`, `requirements.txt`, `Dockerfile` and the `faiss_index_store` folder to a Docker Space.
2. Keep `sdk: docker` and `app_port: 7860` at the top of the Space's own README.
3. Add `GROQ_API_KEY` as a secret in the Space settings.

## Files

- `app.py`: the app. `test_app.py`: its tests.
- `faiss_index_store/`: the sample document, *Hands-On Python* by Dr. Andrew N. Harrington, [CC BY-NC-SA 3.0 US](https://creativecommons.org/licenses/by-nc-sa/3.0/us/), prepared for search.
- `Task4_RAG_Chatbot_Logic.ipynb`: the first experiments. The PDF next to it is an export of the first version, with the retired Llama 3.1 model.
