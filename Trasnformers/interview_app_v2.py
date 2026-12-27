"""Run with py -m streamlit run interview_app_v2.py or import generate_followup in a notebook."""
import json
import re
from functools import lru_cache
from pathlib import Path

import torch

MODEL = Path(__file__).resolve().with_name("interview_model_v2.pt")


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.lower().replace("²", "2"))


@lru_cache(maxsize=1)
def load_model(version):
    # The weights and the matching vocabulary live in the same TorchScript file.
    extra = {"vocab.json": b""}
    network = torch.jit.load(str(MODEL), map_location="cpu", _extra_files=extra)
    vocab = json.loads(extra["vocab.json"])
    reverse_vocab = {i: token for token, i in vocab.items()}
    return network.eval(), vocab, reverse_vocab


def readable(words):
    text = re.sub(r"\s+([,.?!%])", r"\1", " ".join(words))
    text = text.replace(" - ", "-").replace(" ' ", "'")
    for name in ("Random Forest", "Linear Regression", "R2", "F1", "DBSCAN", "K-Means", "KNN"):
        text = re.sub(r"\b" + re.escape(name.lower()) + r"\b", name, text)
    return re.sub(r"(^|[?!] )([a-z])", lambda m: m[1] + m[2].upper(), text)


@torch.inference_mode()
def predict(question, answer):
    if not question.strip() or not answer.strip():
        raise ValueError("Enter a question and a candidate answer.")
    model, vocab, reverse = load_model(MODEL.stat().st_mtime_ns)
    words = tokenize(question) + ["<sep>"] + tokenize(answer)
    if len(words) > 128:
        raise ValueError("Shorten the question and answer to 128 tokens combined.")
    unknown = sorted({word for word in words if word not in vocab})
    input_ids = torch.tensor([vocab.get(w, vocab["<unk>"]) for w in words])
    memory = model.encode(input_ids)
    generated = [vocab["<sos>"]]
    for _ in range(30):
        scores = model.decode(torch.tensor(generated), memory)[-1].clone()
        scores[[vocab["<pad>"], vocab["<unk>"], vocab["<sep>"], vocab["<sos>"]]] = -torch.inf
        next_id = int(scores.argmax())
        if next_id == vocab["<eos>"]:
            break
        generated.append(next_id)
    return readable([reverse[i] for i in generated[1:]]), unknown


def generate_followup(question, answer):
    """Use this function directly in a notebook."""
    return predict(question, answer)[0]


def run_app():
    import streamlit as st
    st.set_page_config(page_title="ML interview practice", page_icon="💬")
    st.title("ML interview practice")
    st.caption("Transformer v2 · Runs locally · One follow-up per answer")
    if not MODEL.exists():
        st.error("Place interview_model_v2.pt in the same folder as this script, then refresh.")
        st.stop()

    question = st.text_input("Interview question", "Why did you choose Random Forest?")
    answer = st.text_area("Candidate answer", height=100,
                          placeholder="Type your answer in a sentence or two in English.")
    if st.button("Generate follow-up", type="primary"):
        try:
            follow_up, unknown = predict(question, answer)
        except ValueError as error:
            st.warning(str(error))
        else:
            if follow_up:
                st.session_state.setdefault("attempts", []).insert(0, (question, answer, follow_up, unknown))
                st.session_state.attempts = st.session_state.attempts[:10]
            else:
                st.warning("The model ended its response early. Try rephrasing your answer.")

    attempts = st.session_state.get("attempts", [])
    if attempts and attempts[0][:2] == (question, answer):
        _, _, follow_up, unknown = attempts[0]
        st.subheader("AI interviewer")
        st.success(follow_up)
        if unknown:
            st.caption("Words mapped to the unknown token")
            st.text(", ".join(unknown[:15]))
    if attempts:
        with st.expander("Compare your last answers"):
            for q, a, f, _ in attempts:
                st.text(q)
                st.text(a)
                st.write(f)
                st.divider()
            if st.button("Clear history"):
                st.session_state.attempts = []
                st.rerun()
    st.caption("This small model practises ten ML topics. It can miss a detail or ask an unrelated question.")


if __name__ == "__main__":
    run_app()
