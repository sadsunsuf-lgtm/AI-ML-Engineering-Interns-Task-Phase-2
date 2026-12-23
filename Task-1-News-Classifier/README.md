# Task 1: News topic classifier with BERT

Sorts a news headline into World, Sports, Business or Sci/Tech.

**[Try the demo on Hugging Face](https://huggingface.co/spaces/SanaNasir/News-Topic-Classifier)**. It sleeps when nobody uses it, so the first visit is slow.

## How it works

- **Data:** AG News, using 10,000 items for training and 2,000 for testing.
- **Model:** `bert-base-uncased` with a layer for the 4 topics, fine-tuned for 2 epochs with the Hugging Face Trainer in Google Colab.
- **Result:** 91.2% accuracy and 91.3% F1 on the 2,000 test items.
- **Page:** a Gradio app that shows the topic of the headline you type.

No other type of model was trained on the same data, so this project does not show how much BERT adds over a simpler method.

## Files

- `Task1_News_Topic_Classifier_BERT.ipynb`: training and evaluation. Open it in Google Colab with a GPU.
- `app.py` and `requirements.txt`: the Gradio page.
- Three screenshots of the demo.

The trained model files are too large for this folder. They are in the [files of the demo](https://huggingface.co/spaces/SanaNasir/News-Topic-Classifier/tree/main). To run the page on your computer, clone that Space, because `app.py` looks for the model in its own folder.
