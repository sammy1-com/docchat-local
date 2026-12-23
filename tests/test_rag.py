import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "sample" / "bike_maintenance.md"


def words(n, tag):
    return " ".join(f"{tag}{i}" for i in range(n))


def test_chunk_size_and_overlap():
    text = "\n\n".join(words(60, f"p{i}w") for i in range(6))
    chunks = rag.chunk(text, "a.txt", max_words=130)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c["text"].split()) <= 130 + 60  # overlap paragraph may push it over a little
    # last paragraph of chunk 1 starts chunk 2
    last = chunks[0]["text"].split("\n\n")[-1]
    assert chunks[1]["text"].split("\n\n")[0] == last
    assert [c["number"] for c in chunks] == list(range(1, len(chunks) + 1))


def test_chunk_handles_edge_cases():
    assert rag.chunk("", "empty.txt") == []
    assert rag.chunk("   \n\n  \n", "blank.txt") == []
    one = rag.chunk("just one paragraph", "x.txt")
    assert len(one) == 1 and one[0]["file"] == "x.txt"
    huge = rag.chunk(words(500, "w"), "long.txt", max_words=180)
    assert len(huge) == 3  # one long paragraph is cut by words


def test_every_paragraph_is_kept():
    text = SAMPLE.read_text(encoding="utf-8")
    joined = " ".join(c["text"] for c in rag.chunk(text, "s.md"))
    assert "Keep the bike indoors" in joined
    assert "barrel adjuster" in joined


def test_retrieval_finds_the_right_chunk():
    chunks = rag.chunk(SAMPLE.read_text(encoding="utf-8"), "bike.md", max_words=80)
    index = rag.build_index(chunks)
    top = rag.retrieve(index, "How often should I lube the chain?", k=2)
    assert "lube" in top[0]["text"]
    top = rag.retrieve(index, "what pressure for the tyres", k=1)
    assert "pressure" in top[0]["text"]


def test_retrieve_with_no_overlap_or_no_index():
    index = rag.build_index(rag.chunk("apples and pears", "f.txt"))
    assert rag.retrieve(index, "quantum chromodynamics") == []
    assert rag.retrieve(None, "anything") == []
    assert rag.build_index([]) is None


def test_prompt_numbers_passages():
    passages = [
        {"file": "a.md", "number": 1, "text": "first"},
        {"file": "b.md", "number": 3, "text": "second"},
    ]
    messages = rag.build_prompt("why?", passages)
    assert messages[0]["role"] == "system" and "[1]" in messages[0]["content"]
    user = messages[1]["content"]
    assert "[1] (a.md, chunk 1)" in user and "[2] (b.md, chunk 3)" in user
    assert user.endswith("Question: why?")


class FakeHandler(BaseHTTPRequestHandler):
    seen = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeHandler.seen = {"path": self.path, "auth": self.headers.get("Authorization"), "body": body}
        reply = json.dumps({"choices": [{"message": {"content": "  Pump to 60 PSI [1].  "}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_server():
    server = HTTPServer(("127.0.0.1", 0), FakeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1/"
    server.shutdown()


def test_ask_against_fake_server(fake_server):
    messages = rag.build_prompt("tyres?", [{"file": "a", "number": 1, "text": "t"}])
    answer = rag.ask(fake_server, "tiny", messages, api_key="secret")
    assert answer == "Pump to 60 PSI [1]."
    assert FakeHandler.seen["path"] == "/v1/chat/completions"
    assert FakeHandler.seen["auth"] == "Bearer secret"
    assert FakeHandler.seen["body"]["model"] == "tiny"


def test_ask_raises_when_unreachable():
    with pytest.raises(rag.NoModel):
        rag.ask("http://127.0.0.1:1/v1", "m", [], timeout=2)
