# docchat-local

Reading a long document to find one answer: upload it, ask a question, get the matching passages and an answer from your own local model.

![docchat-local](docs/screenshot.jpg)

## Run it

```
pip install -r requirements.txt
streamlit run app.py
python -m pytest
```

Notes:
- Screenshot is retrieval-only mode with the sample document, because no model was running. Without a model the app shows the best matching passages and says so.
- Any OpenAI-compatible endpoint works (Ollama, vLLM, LM Studio). `ask` is tested against a small fake HTTP server, not against a real model.
- Retrieval is TF-IDF word matching, so a question that shares no words with the text finds nothing. PDF upload appears only if `pypdf` is installed and was not tested with real PDFs.
