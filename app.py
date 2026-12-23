from pathlib import Path

import streamlit as st

import rag

try:
    import pypdf
except ImportError:
    pypdf = None

SAMPLE = Path(__file__).parent / "sample" / "bike_maintenance.md"

st.set_page_config(page_title="docchat-local", layout="wide")
st.markdown(
    """
    <style>
    h1, h2, h3 { font-family: Georgia, "Times New Roman", serif; letter-spacing: 0; }
    .note { border-left: 3px solid #5b6b2f; padding: 0.4rem 0.8rem; background: #ece7da; }
    </style>
    """,
    unsafe_allow_html=True,
)

for key, default in (("docs", {}), ("history", [])):
    if key not in st.session_state:
        st.session_state[key] = default


def read_upload(upload):
    if upload.name.lower().endswith(".pdf"):
        reader = pypdf.PdfReader(upload)
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return upload.getvalue().decode("utf-8", errors="replace")


@st.cache_resource(show_spinner=False)
def make_index(items):
    chunks = []
    for name, text in items:
        chunks.extend(rag.chunk(text, name))
    return rag.build_index(chunks), len(chunks)


with st.sidebar:
    st.header("Documents")
    types = ["txt", "md"] + (["pdf"] if pypdf else [])
    uploads = st.file_uploader("Upload files", type=types, accept_multiple_files=True)
    for upload in uploads or []:
        st.session_state.docs[upload.name] = read_upload(upload)
    if st.button("Use the sample document"):
        st.session_state.docs[SAMPLE.name] = SAMPLE.read_text(encoding="utf-8")
    if st.session_state.docs and st.button("Clear documents"):
        st.session_state.docs = {}
        st.session_state.history = []
        st.rerun()

    st.header("Retrieval")
    top_k = st.slider("Passages per question", 1, 8, 4)

    st.header("Model")
    base_url = st.text_input("Base URL", "http://localhost:11434/v1")
    model = st.text_input("Model", "llama3.2")
    api_key = st.text_input("API key (optional)", type="password")

st.title("docchat-local")
st.caption("Ask a question about your own documents. Answers come from a local model, passages are found with TF-IDF.")

index, n_chunks = make_index(tuple(sorted(st.session_state.docs.items())))
if st.session_state.docs:
    st.markdown(
        f"<div class='note'>{len(st.session_state.docs)} document(s) loaded: "
        f"{n_chunks} chunks. {', '.join(st.session_state.docs)}</div>",
        unsafe_allow_html=True,
    )
else:
    st.info("Upload a document or use the sample from the sidebar to begin.")


def show_sources(passages, expanded=False):
    with st.expander(f"Source passages ({len(passages)})", expanded=expanded):
        for i, p in enumerate(passages, 1):
            st.markdown(f"**[{i}] {p['file']}, chunk {p['number']}** (score {p['score']:.2f})")
            st.text(p["text"])


for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("passages"):
            show_sources(turn["passages"], turn.get("offline", False))

question = st.chat_input("Ask about your documents", disabled=index is None)
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    passages = rag.retrieve(index, question, top_k)
    offline = False
    with st.chat_message("assistant"):
        if not passages:
            answer = "Nothing in the loaded documents shares words with that question."
        else:
            try:
                with st.spinner("Asking the model"):
                    answer = rag.ask(base_url, model, rag.build_prompt(question, passages), api_key)
            except rag.NoModel:
                offline = True
                answer = "No model reachable: showing the best matching passages."
        st.markdown(answer)
        if passages:
            show_sources(passages, offline)
    st.session_state.history.append(
        {"role": "assistant", "content": answer, "passages": passages, "offline": offline}
    )
