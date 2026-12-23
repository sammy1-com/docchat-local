"""Chunking, TF-IDF retrieval and the model call for docchat-local."""
import json
import urllib.error
import urllib.request

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

CHUNK_WORDS = 180


def split_long(paragraph, limit):
    # A single paragraph longer than the limit would never fit, so cut it by words.
    words = paragraph.split()
    return [" ".join(words[i:i + limit]) for i in range(0, len(words), limit)]


def chunk(text, filename="text", max_words=CHUNK_WORDS):
    """Group paragraphs into chunks of about max_words, repeating the last
    paragraph of each chunk at the start of the next one."""
    paragraphs = []
    for p in text.replace("\r\n", "\n").split("\n\n"):
        p = " ".join(p.split())
        if p:
            paragraphs.extend(split_long(p, max_words))

    chunks = []
    current = []
    count = 0
    for p in paragraphs:
        n = len(p.split())
        if current and count + n > max_words:
            chunks.append(current)
            current = [current[-1]]  # overlap
            count = len(current[0].split())
        current.append(p)
        count += n
    if current:
        chunks.append(current)

    return [
        {"file": filename, "number": i + 1, "text": "\n\n".join(parts)}
        for i, parts in enumerate(chunks)
    ]


def build_index(chunks):
    if not chunks:
        return None
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    except ValueError:  # only stop words, nothing to index
        return None
    return {"vectorizer": vectorizer, "matrix": matrix, "chunks": chunks}


def retrieve(index, question, k=4):
    """Return up to k chunks that share words with the question, best first."""
    if index is None:
        return []
    query = index["vectorizer"].transform([question])
    scores = linear_kernel(query, index["matrix"]).ravel()
    order = scores.argsort()[::-1][:k]
    return [dict(index["chunks"][i], score=float(scores[i])) for i in order if scores[i] > 0]


def build_prompt(question, passages):
    numbered = "\n\n".join(
        f"[{i}] ({p['file']}, chunk {p['number']})\n{p['text']}"
        for i, p in enumerate(passages, 1)
    )
    system = (
        "You answer questions using only the numbered passages you are given. "
        "Cite the passages you used as [1], [2]. If the passages do not contain "
        "the answer, say so instead of guessing."
    )
    user = f"Passages:\n\n{numbered}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


class NoModel(Exception):
    pass


def ask(base_url, model, messages, api_key="", timeout=60):
    """Call an OpenAI-compatible /chat/completions endpoint. Raises NoModel
    if the server cannot be reached or answers with something unusable."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.2}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
        return data["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as err:
        raise NoModel(str(err)) from err
