from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_sample_then_question_without_model():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    next(b for b in at.sidebar.button if "sample" in b.label).click().run()
    # point at a port nothing listens on so the offline path is used
    next(t for t in at.sidebar.text_input if t.label == "Base URL").set_value("http://127.0.0.1:1/v1").run()
    at.chat_input[0].set_value("How often should I lube the chain?").run()
    assert not at.exception
    messages = [m for m in at.chat_message]
    assert "No model reachable" in messages[-1].markdown[0].value
