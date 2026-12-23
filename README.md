# AI & ML Engineering Internship: Phase 2

Five internship tasks by Sana Nasir, an AI automation developer in Karachi, Pakistan. They cover text classification, a machine learning pipeline, a model that reads photos and numbers together, a PDF chatbot and support ticket tagging.

| Task | What it does | Result |
| :--- | :--- | :--- |
| [1. News classifier](Task-1-News-Classifier) | Fine-tunes BERT to sort headlines into World, Sports, Business and Sci/Tech | 91.2% accuracy on 2,000 test items |
| [2. Customer churn](Task-2-Customer-Churn) | A scikit-learn pipeline that predicts which customers will leave | 78.8% accuracy (always "will stay" gives 73.4%), finds 52% of the leavers |
| [3. House prices](Task-3-Multimodal-House-Price-Prediction) | A CNN for the photo joined with a small network for the numbers | Numbers only: average error $282,633. With photos: $334,913, so the photos did not help |
| [4. PDF chatbot](Task-4-RAG-Chatbot) | Answers questions about a PDF you upload and shows the pages it used | Streamlit app with tests |
| [5. Ticket tagging](Task-5-Auto%20Tagging-Tickets-LLM) | Tags support tickets with an LLM, with and without examples in the prompt | 7 of 10 first tags correct with both prompts |

Each folder has its own README with the details and the steps to run it.

## Demos

- [News classifier](https://huggingface.co/spaces/SanaNasir/News-Topic-Classifier)
- [PDF chatbot](https://huggingface.co/spaces/SanaNasir/agentic-rag-pdf)

They run on free Hugging Face Spaces and sleep when nobody uses them, so the first visit is slow.

## Run a task

Clone the repository, open the folder of a task and install its packages in a new environment. Each task has its own versions, so use one environment per task. For example, the PDF chatbot:

```bash
git clone https://github.com/sadsunsuf-lgtm/AI-ML-Engineering-Interns-Task-Phase-2.git
cd AI-ML-Engineering-Interns-Task-Phase-2/Task-4-RAG-Chatbot
python -m venv .venv
.venv\Scripts\activate        # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

It also needs a free Groq API key, see [its README](Task-4-RAG-Chatbot). Tasks 1 and 5 are easiest to open in Google Colab.

The files ending in "Colab.pdf" are exports of the first versions of the notebooks.

## Tools

Python, BERT, Hugging Face Transformers, scikit-learn, Keras, LangChain, FAISS, Groq, Streamlit and Gradio.
