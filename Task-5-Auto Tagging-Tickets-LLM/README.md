# Task 5: Support ticket tagging with an LLM

Asks an LLM for the 3 most likely tags of a support ticket, such as Billing or Technical Support. It compares a prompt without examples (zero-shot) with a prompt that shows examples (few-shot).

## Result

The first tag was correct for 7 of 10 tickets with both prompts, so the examples did not make it more accurate. The test is very small: 10 tickets, written for this task.

These answers came from `llama-3.1-8b-instant`, which Groq has since retired. The notebook now uses `openai/gpt-oss-20b`. It has not been run with that model yet, so its results can differ.

## Run it

1. Open `Task5_Auto_Tagging_LLM.ipynb` in Google Colab.
2. Save a [Groq API key](https://console.groq.com/keys) as `GROQ_API_KEY` under Secrets (the key icon on the left).
3. Run all cells.

The PDF is an export of the first version. Its zero-shot score is too low, because that version misread those answers.
