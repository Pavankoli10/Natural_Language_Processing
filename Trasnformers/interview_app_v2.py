"""Run with py -m streamlit run interview_app_v2.py or import generate_followup in a notebook."""
import json
import re
from streamlit import cache_resource
from pathlib import Path

import torch

MODEL = Path(__file__).resolve().with_name("interview_model_v2.pt")


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text.lower().replace("²", "2"))


@cache_resource(show_spinner=False)
def load_model(version):
    # The weights and the matching vocabulary live in the same TorchScript file.
    extra = {"vocab.json": b""}
    torch.set_num_threads(2)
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


# Only the model and the static interface are shared between sessions.
# The component sends a question and an answer only when Generate is pressed.
def _process_request():
    import streamlit as st

    request = st.session_state.get("interview_lab")
    if not isinstance(request, dict):
        return

    request_id = request.get("id")
    if not isinstance(request_id, str) or len(request_id) > 80:
        return
    question, answer = request.get("question"), request.get("answer")
    result = {"id": request_id}
    try:
        if not isinstance(question, str) or not isinstance(answer, str):
            raise ValueError("Enter a question and an answer.")
        if len(question) > 350 or len(answer) > 5000:
            raise ValueError("Shorten your question or answer.")
        follow, unknown = predict(question, answer)
        if not follow:
            raise ValueError("The model stopped early. Try rephrasing your answer.")
        result.update(follow=follow, unknown=unknown)
    except ValueError as exc:
        result["error"] = str(exc)
    except (OSError, RuntimeError, KeyError):
        result["error"] = "Could not run the model. Check interview_model_v2.pt and retry."

    st.session_state["lab_response"] = result


def run_app():
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(
        page_title="Interview Lab · ML Interview Practice",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    if not MODEL.is_file():
        st.error("Place interview_model_v2.pt beside this Python file and refresh.")
        st.stop()

    @st.cache_resource(show_spinner=False)
    def interface_files():
        # Serve only these bundled assets. The model and other project files
        # remain outside the directory served by the component.
        from base64 import b64decode
        from tempfile import TemporaryDirectory

        folder = TemporaryDirectory(prefix="interview_lab_")
        root = Path(folder.name)
        for filename, source in UI_FILES.items():
            (root / filename).write_text(source, encoding="utf-8")
        for filename, encoded in FONT_DATA.items():
            (root / filename).write_bytes(b64decode(encoded))
        return folder

    st.markdown(PAGE_STYLE, unsafe_allow_html=True)
    view = components.declare_component("interview_lab", path=interface_files().name)
    view(
        key="interview_lab",
        on_change=_process_request,
        response=st.session_state.get("lab_response"),
        default=None,
    )


# All layout rules and interface assets are included here for single-file use.
PAGE_STYLE = """
<style>
    [data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer,
    [data-testid="stDecoration"], [data-testid="stStatusWidget"] {display:none!important}
    [data-testid="stAppViewContainer"], .stApp, [data-testid="stMain"] {
        background:#f7f8fc; overflow:hidden;
    }
    .block-container, [data-testid="stMainBlockContainer"] {
        margin:0!important; padding:0!important; max-width:100%!important;
        width:100%!important; height:100dvh;
    }
    [data-testid="stVerticalBlock"] {gap:0!important}
    [data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"]) {
        display:none!important
    }
    iframe[title$=".interview_lab"], iframe[data-testid="stCustomComponentV1"] {
        display:block!important; width:100%!important; border:0!important;
        height:100vh!important; height:100dvh!important;
    }
</style>
"""

UI_FILES = {
    "index.html": r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#f7f8fc">
  <title>Interview Lab · ML Interview Practice</title>
  <meta name="description" content="Practice a machine learning interview and generate a follow-up question using an encoder–decoder Transformer.">
  <link rel="icon" href="./mark.svg" type="image/svg+xml">
  <link rel="stylesheet" href="./styles.css">
  <script type="module" src="./app.js"></script>
</head>
<body>
<div class="app-viewport">
<svg xmlns="http://www.w3.org/2000/svg" class="symbols" aria-hidden="true" focusable="false">
  <symbol id="history-icon" viewBox="0 0 24 24"><path d="M3 10a9 9 0 1 1 1 6M3 4v6h6M12 7v5l3 2"/></symbol>
  <symbol id="info" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9.3"/><path d="M12 11v5m0-9v.3"/></symbol>
  <symbol id="chip" viewBox="0 0 24 24"><rect x="5" y="5" width="14" height="14" rx="3"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/></symbol>
  <symbol id="shuffle" viewBox="0 0 24 24"><path d="M3 6h2.3c5.2 0 7.3 12 12.6 12H21m-3-3 3 3-3 3M3 18h2.3c1.9 0 3.4-1.6 4.7-3.4M14 9.2C15.3 7.3 16.5 6 18 6h3m-3-3 3 3-3 3"/></symbol>
  <symbol id="chevron" viewBox="0 0 24 24"><path d="m6 9 6 6 6-6"/></symbol>
  <symbol id="bulb" viewBox="0 0 24 24"><path d="M9 17c0-3-4-3.5-4-8a7 7 0 1 1 14 0c0 4.5-4 5-4 8ZM10 21h4m-5-12a3 3 0 0 1 3-3"/></symbol>
  <symbol id="lock" viewBox="0 0 24 24"><rect x="4.5" y="10" width="15" height="11" rx="2.5"/><path d="M8 10V7a4 4 0 1 1 8 0v3m-4 5v2"/></symbol>
  <symbol id="chat" viewBox="0 0 24 24"><path d="M8 18.5 3 22l.9-6.2a9.7 9.7 0 0 1-1.4-5.1C2.5 5.8 6.6 2 12 2s9.5 3.8 9.5 8.7-4.1 8.8-9.5 8.8c-1.5 0-2.8-.4-4-1Z"/><path d="M8 11h.1m3.9 0h.1m3.9 0h.1" stroke-width="2.7"/></symbol>
  <symbol id="close" viewBox="0 0 24 24"><path d="M6 6l12 12m0-12L6 18"/></symbol>
  <symbol id="check" viewBox="0 0 24 24"><path d="m4 13 5 5L20 6"/></symbol>
  <symbol id="edit" viewBox="0 0 24 24"><path d="m3 21 5-1 13-13-4-4L4 16Zm11-15 4 4"/></symbol>
  <symbol id="copy-icon" viewBox="0 0 24 24"><rect x="8" y="8" width="13" height="13" rx="2.4"/><path d="M15 5V4a1.5 1.5 0 0 0-1.5-1.5H5A2.5 2.5 0 0 0 2.5 5v8.5A1.5 1.5 0 0 0 4 15h1"/></symbol>
</svg>
<header>
  <div class="bar">
    <div class="brand"><img src="./mark.svg" width="39" height="39" alt="">Interview Lab</div>
    <nav aria-label="Practice tools">
      <button data-dialog="about" aria-label="Model info" class="model-button"><svg><use href="#info"/></svg><span>Model info</span></button>
      <button data-dialog="history" class="history-button"><svg><use href="#history-icon"/></svg>History<span id="qty" hidden></span></button>
    </nav>
  </div>
</header>
<main>
  <section class="prompt" aria-labelledby="question">
    <img src="./conversation.svg" alt="" class="art">
    <div class="kicker"><svg><use href="#chip"/></svg>Machine learning</div>
    <h1 id="question" aria-live="polite">Why did you choose Random Forest?</h1>
    <div class="options">
      <button class="choose" data-dialog="picker" aria-haspopup="dialog">Change question <svg><use href="#chevron"/></svg></button>
      <button id="random"><svg><use href="#shuffle"/></svg>Shuffle</button>
    </div>
  </section>

  <form id="practice" class="paper">
    <div class="between">
      <label for="answer">Your answer</label>
      <button type="button" id="sample" class="link"><svg><use href="#bulb"/></svg>Try an example</button>
    </div>
    <div class="editor">
      <textarea id="answer" placeholder="Type your answer as you would in an interview…" aria-describedby="limit" maxlength="5000" required></textarea>
      <div class="editor-footer">
        <button type="button" id="erase" hidden>Clear answer</button>
        <button type="button" class="meter" id="limit" data-dialog="about" title="How tokens are counted"><span id="n">0</span> / 128 tokens <svg><use href="#info"/></svg></button>
      </div>
    </div>
    <div id="error" role="alert" hidden></div>
    <div class="between end">
      <span class="privacy"><svg><use href="#lock"/></svg>History stays in this tab</span>
      <button class="primary" id="generate" type="submit" disabled><svg><use href="#chat"/></svg><span>Loading model…</span></button>
    </div>
  </form>
  <section class="paper response" id="response" aria-live="polite" tabindex="-1" hidden>
    <div class="between">
      <h2><img width="29" height="29" alt="" src="./mark.svg">AI interviewer</h2>
      <button id="copy" class="link"><svg><use href="#copy-icon"/></svg><span>Copy</span></button>
    </div>
    <p id="reply"></p>
    <details id="unknown" hidden><summary></summary><p></p></details>
  </section>
</main>
<dialog id="picker" aria-labelledby="picker-title">
  <div class="dialog-heading"><h2 id="picker-title">Change question</h2><button aria-label="Close" data-close><svg><use href="#close"/></svg></button></div>
  <div class="scroll">
    <button class="write link" id="write"><svg><use href="#edit"/></svg>Write your own question</button>
    <form id="edit-form" hidden>
      <label for="custom">Interview question</label>
      <textarea id="custom" required maxlength="350" placeholder="Enter an ML interview question"></textarea>
      <p id="custom-error" role="alert" hidden></p><button class="primary">Use question</button>
    </form>
    <div id="choices"></div>
  </div>
</dialog>
<dialog id="history" aria-labelledby="history-title">
  <div class="dialog-heading"><h2 id="history-title">Practice history</h2><button aria-label="Close" data-close><svg><use href="#close"/></svg></button></div>
  <div class="scroll">
    <p id="history-help"></p>
    <div id="attempts"></div>
    <button id="clear" class="link" hidden>Clear history</button>
  </div>
</dialog>
<dialog id="about" aria-labelledby="about-title">
  <div class="dialog-heading"><h2 id="about-title">About the model</h2><button aria-label="Close" data-close><svg><use href="#close"/></svg></button></div>
  <div class="scroll about">
    <h3>How it works</h3>
    <p>An encoder–decoder Transformer reads your interview question and answer, then generates a follow-up one token at a time. When you select Generate follow-up, the Streamlit server runs your question and answer through the trained PyTorch model.</p>
    <h3>What to expect</h3>
    <p>The model trained on 412 examples across 10 machine learning topics. It works best with short English answers and familiar questions. It can miss details or ask an unrelated follow-up.</p>
    <h3>Why 128 tokens?</h3>
    <p>The limit includes the question, one separator and your answer. Words and punctuation each count as tokens. Words outside the vocabulary share a single unknown token.</p>
    <h3>Practice history</h3>
    <p>The last 10 attempts stay in this tab. Refreshing the page clears them.</p>
  </div>
</dialog>
</div>
</body>
</html>
""",
    "styles.css": r"""@font-face{font-family:DM;src:url('./dm-400.woff') format('woff');font-weight:400;font-display:swap}
@font-face{font-family:DM;src:url('./dm-700.woff') format('woff');font-weight:700;font-display:swap}
:root{font:100%/1.55 DM,Arial,sans-serif;color:#1b1d32;--purple:#5741d9;--muted:#686b80;--line:#e5e5ee;--wash:#f2f0ff}
*{box-sizing:border-box}
body,p,h1,h2,h3{margin:0}
body{background:#f7f8fc;min-height:100vh}
[hidden],.symbols{display:none!important}
button,textarea{font:inherit;color:inherit}
button{display:inline-flex;align-items:center;justify-content:center;gap:8px;font-size:.94rem;line-height:1.25;font-weight:700;background:none;border:0;border-radius:10px;padding:10px 14px;cursor:pointer;transition:background-color .15s,color .15s,box-shadow .15s}
button:hover{background:#f3f3f9}
button:focus-visible,summary:focus-visible{outline:3px solid #9889ff;outline-offset:2px}
button:disabled{cursor:wait;opacity:.78}
button:active:not(:disabled){transform:translateY(1px)}
svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex:none}
header{border-bottom:1px solid var(--line);background:#fff}
.bar,.between,.dialog-heading{display:flex;align-items:center;justify-content:space-between;gap:12px}
.bar{max-width:1176px;margin:auto;padding:0 44px;height:80px}
.brand,nav,.options,.kicker,.privacy,.response h2{display:flex;align-items:center}
.brand{gap:10px;font-size:1.4rem;letter-spacing:-.055em;font-weight:700}
nav{gap:12px;color:#494a60}
.history-button{border:1px solid #dddfe9;color:#34354e;box-shadow:0 2px 3px #23264705;padding:10px 16px}
#qty{background:var(--wash);font-size:.8125rem;color:var(--purple);border-radius:20px;min-width:20px;line-height:20px;padding:0 4px}
main{width:min(880px,100% - 72px);margin:clamp(32px,6vh,66px) auto 80px;display:grid;grid-template-columns:minmax(0,1fr);gap:24px}
.prompt,.paper{border-radius:22px}
.prompt{isolation:isolate;position:relative;overflow:hidden;padding:36px 42px 37px;color:white;background:radial-gradient(ellipse 58% 126% at 89% 78%,#6550de 0%,#4e3cc1 38%,transparent 93%),linear-gradient(110deg,#211b55 0%,#30247f 55%,#382c9a 100%);box-shadow:0 4px 10px #2211630b}
.art{position:absolute;right:1%;top:50%;transform:translateY(-50%);width:44%;z-index:-1;pointer-events:none}
.prompt::before{content:"";position:absolute;inset:0;z-index:-2;background-image:radial-gradient(#f0f1ff50 .9px,transparent 1.1px);background-size:15px 15px;mask-image:linear-gradient(90deg,transparent 36%,#0008 64%,#0000 81%,#0009)}
.kicker{font-size:.8125rem;text-transform:uppercase;font-weight:700;letter-spacing:.12em;gap:9px;color:#d4cdff}
.kicker svg{width:19px;height:19px}
h1{font-size:clamp(1.95rem,3.4vw,2.375rem);letter-spacing:-.04em;line-height:1.18;max-width:60%;margin:18px 0 30px;overflow-wrap:anywhere;text-wrap:balance}
h1.long{font-size:1.75rem}
.options{gap:10px}
.options button{font-size:.91rem;min-height:42px}
.choose{border:1px solid #ffffff5c;background:#ffffff16;gap:13px}
.choose svg{width:17px}
.options button:hover{background:#ffffff27}
#random{color:#f4f1ff}
.paper{padding:27px 32px 30px;background:white;border:1px solid #e2e3ee;box-shadow:0 4px 7px #30365d03,0 8px 26px #2c325606}
label,h2{font-size:1.35rem;font-weight:700;letter-spacing:-.035em;line-height:1.3}
.link{color:var(--purple);padding:7px;gap:6px;margin-right:-6px}
.link:hover,.meter:hover,#erase:hover{background:var(--wash);color:#432db9}
.editor{border:1.5px solid #d7d8e5;margin:16px 0 22px;border-radius:13px;overflow:hidden;background:#fdfdff;transition:border-color .2s,box-shadow .2s}
.editor:focus-within,#custom:focus{border-color:#7965ed;box-shadow:0 0 0 3px #ece8ff;background:white}
textarea{display:block;border:0;width:100%;background:none;resize:vertical;min-height:110px;line-height:1.65;outline:none}
#answer{font-size:1.0625rem;padding:16px 18px 0;height:135px;resize:none}
textarea::placeholder{color:#777b91;opacity:1}
.editor-footer{display:flex;align-items:center;justify-content:flex-end;min-height:42px;padding:3px 12px 9px}
.meter,#erase{color:var(--muted);font-size:.875rem;font-weight:400;gap:4px;padding:5px 6px;border-radius:6px}
.meter svg{width:16px;height:16px;margin-left:2px}
#erase{margin-right:auto}
.privacy{font-size:.91rem;color:var(--muted);gap:7px}
.privacy svg{width:17px;height:17px}
.primary{background:#6147e8;color:white;padding:15px 22px;gap:10px;font-size:1rem;border-radius:11px;box-shadow:inset 0 1px 0 #ffffff1c,0 3px 6px #4229b31a}
.primary:hover{background:#5139d4}
#error,.meter.over,#custom-error{color:#af2639}
#error,#custom-error{margin:-6px 0 14px;font-size:.95rem}
.response{scroll-margin:26px;outline:none}
.response h2{gap:9px;font-size:1.15rem;color:var(--purple)}
#reply{margin-top:14px;font-size:1.35rem;font-weight:700;line-height:1.4;letter-spacing:-.02em}
details{font-size:.94rem;margin-top:18px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted)}
summary{cursor:pointer}
details p{margin-top:7px;overflow-wrap:anywhere}
body:has(dialog[open]){overflow:hidden}
dialog{width:min(560px,100% - 30px);background:white;border:none;padding:0;border-radius:20px;max-height:86dvh;box-shadow:0 30px 70px #17113a33;color:inherit}
dialog[open]{display:flex;flex-direction:column}
dialog::backdrop{background:#11103473;backdrop-filter:blur(3px)}
.dialog-heading{padding:17px 22px 17px 28px;border-bottom:1px solid var(--line)}
.dialog-heading button{padding:9px}
.scroll{padding:22px 28px 28px;overflow-y:auto;overscroll-behavior:contain}
.about p,#history-help{color:#585970;font-size:1rem;line-height:1.6}
.about h3{font-size:1.05rem;margin:20px 0 4px}
.about h3:first-child{margin-top:0}
.write{padding:11px;margin:0 0 13px;width:100%;background:var(--wash)}
.write:hover{background:#e9e5ff}
#choices{display:grid;gap:3px}
#choices button{text-align:left;justify-content:space-between;padding:13px;font-size:1rem;line-height:1.4;font-weight:400}
#choices .selected{background:var(--wash);color:var(--purple);font-weight:700}
#custom{border:1px solid #dad8eb;padding:12px;border-radius:9px;margin:10px 0 15px;min-height:80px}
#edit-form{padding-bottom:18px;margin-bottom:12px;border-bottom:1px solid var(--line)}
#edit-form label{font-size:1rem}
#edit-form .primary{padding:11px 15px}
article{padding:20px 0 15px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
article h3{font-size:1.1rem}
article p{color:#65637c;margin:7px 0;white-space:pre-wrap}
article strong{display:block}
article button{margin:7px 0 0 -6px}
#clear{margin-top:18px;color:#a32e57}
@media(max-width:780px){
 .bar{padding:0 26px;height:70px}
 .prompt{padding:30px}
 main{width:calc(100% - 44px);margin-top:30px;gap:20px}
 .paper{padding:24px}
 .art{width:46%;right:-2%}
}
@media(max-width:600px){
 .bar{height:68px;padding:0 16px}
 .brand{font-size:1.16rem;gap:6px}
 .brand img{width:32px;height:32px}
 nav{gap:3px}
 .model-button span{display:none}
 .model-button{padding:10px}
 .history-button{font-size:.875rem;gap:6px;padding:9px 10px}
 .history-button svg{width:17px;height:17px}
 main{width:calc(100% - 30px);margin:20px auto 55px;gap:16px}
 .paper,.prompt{border-radius:18px}
 .prompt{padding:24px 20px 22px}
 .kicker{font-size:.75rem;gap:7px;letter-spacing:.095em}
 .kicker svg{width:17px;height:17px}
 .art{width:47%;right:-5%;top:43%}
 h1,h1.long{margin:16px 0 24px;font-size:clamp(1.4rem,6vw,1.8rem);max-width:66%;line-height:1.22}
 h1.long{font-size:1.26rem}
 .options{gap:5px}
 .options button{font-size:.875rem;gap:7px;padding:10px}
 .paper{padding:19px 17px 17px}
 .paper label{font-size:1.2rem}
 .link{font-size:.875rem;gap:4px}
 .link svg{width:18px}
 .editor{margin:12px 0 16px}
 #answer{height:135px;padding:13px 14px;font-size:1rem}
 .editor-footer{padding:3px 8px 7px}
 .end{flex-direction:column-reverse;gap:14px}
 .end .primary{width:100%}
 .privacy{font-size:.875rem}
 .scroll,.dialog-heading{padding:17px 18px}
 #reply{font-size:1.18rem}
}
@media(max-width:370px){
 .prompt{padding:20px 15px}
 .paper{padding:15px 12px}
 .paper label{font-size:1.06rem}
 .options button{padding:9px 8px}
 .brand{font-size:1.04rem}
 .between{gap:4px}
 .bar{padding:0 10px;gap:4px}
 #qty{display:none}
 .meter,#erase{font-size:.8125rem}
}

.app-viewport {height:100vh;height:100dvh;overflow:auto;overscroll-behavior:contain}
.app-viewport:has(dialog[open]) {overflow:hidden}
html,body {height:100%;overflow:hidden}
""",
    "app.js": r"""function tokens(text) {
  return text.toLowerCase().replaceAll('²','2').match(/[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]/gu) ?? [];
}
const examples=new Map([
  ['Why did you choose Random Forest?',[
    'I thought using more trees would always prevent overfitting.',
    'I wanted to know which features mattered most.',
    'I wanted predictions from many trees together instead of a single tree.']],
  ['What is Machine Learning?',[
    'A system learns patterns from examples. I have mostly used it with data that has labels.',
    'In my project we used past station data to predict the number of charging sessions next month.']],
  ['What is Linear Regression?',[
    'My house price model uses area and age. It gives a coefficient for each.',
    'I am worried that my features have a curved relationship with the target.']],
  ['What is overfitting?',[
    'After a few epochs the validation loss increases while the training loss still falls.',
    'My tree has almost one leaf for every example and gets a perfect training score.']],
  ['How does a Decision Tree work?',[
    'I choose a split by measuring the reduction in entropy after it divides the classes.',
    'A decision node could ask if the age is above a particular value.']],
  ['Why do we perform feature scaling?',[
    'I use KNN with age and salary as features, so the units affect which records are close.',
    'I want to use the minimum and maximum to scale a feature that has a very large outlier.']],
  ['How do you evaluate a classification model?',[
    'I inspect the confusion matrix to understand how many examples of each class the model gets wrong.',
    'I compare how many positive examples I detect at different probability thresholds.']],
  ['How do you handle missing values?',[
    'Prices have a few extreme values, so I replace the missing prices with the median.',
    'I create an extra column that is one for missing entries and zero for the rest.']],
  ['What is clustering?',[
    'It finds similar records in the data and groups them without using class labels.',
    'My project used DBSCAN to find clusters of stations using their locations.']],
  ['What is cross validation?',[
    'I put all the records of a customer in one group when I choose my validation folds.',
    'I predict future demand from past records and randomly split the months into folds.']]
]);
const $=id=>document.getElementById(id);
const prompt=$('question'), answer=$('answer'), submit=$('generate'), result=$('response');
const questions=Array.from(examples.keys()), drafts=new Map();
let attempts=[],ready=false,busy=false,pending=null,timer;
const reduce=matchMedia('(prefers-reduced-motion: reduce)');
for (const svg of document.querySelectorAll('svg')) svg.setAttribute('aria-hidden','true');
function create(tag,txt,cls) {
  const node=document.createElement(tag);
  if (txt) node.textContent=txt;
  if (cls) node.className=cls;
  return node;
}
function showError(text='') {
  $('error').hidden=!text;
  $('error').textContent=text;
}
function count(){
  return tokens(prompt.textContent).length+1+tokens(answer.value).length;
}
function controls(){
  submit.disabled=busy||!ready;
  submit.querySelector('span').textContent=busy?'Generating…':ready?'Generate follow-up':'Loading model…';
  answer.readOnly=busy;
  for(const btn of document.querySelectorAll('.options button, #erase, #sample, .history-button')) btn.disabled=busy;
}
function update() {
  result.hidden=true;
  $('erase').hidden=answer.value.length===0;
  $('n').textContent=count();
  $('limit').classList.toggle('over',count()>128);
  showError(count()>128?'Shorten your answer by '+(count()-128)+' token'+(count()===129?'':'s')+' to continue.':'');
  $('sample').hidden=!examples.has(prompt.textContent);
  const isExample=examples.get(prompt.textContent)?.includes(answer.value);
  $('sample').lastChild.textContent=isExample?'Next example':'Try an example';
  drafts.set(prompt.textContent,answer.value);
  answer.setCustomValidity('');
}
function changeQuestion(q) {
  prompt.textContent=q;
  prompt.classList.toggle('long',q.length>52);
  answer.value=drafts.get(q)||'';
  update();
}
answer.addEventListener('input',update);
$('erase').onclick=()=>{answer.value='';update();answer.focus()};
$('sample').onclick=()=>{
  const list=examples.get(prompt.textContent);
  answer.value=list[(list.indexOf(answer.value)+1)%list.length];
  update();
  answer.focus({preventScroll:true});
};
$('random').onclick=()=>{
  const q=questions.filter(s=>s!==prompt.textContent);
  changeQuestion(q[Math.floor(Math.random()*q.length)]);
};
function showResponse(attempt) {
  $('reply').textContent=attempt.follow;
  const words=attempt.unknown;
  $('unknown').hidden=!words.length;
  $('unknown').open=false;
  $('unknown').querySelector('summary').textContent=words.length+(words.length===1?' word':' words')+' outside the model vocabulary';
  $('unknown').querySelector('p').textContent=words.join(', ');
  $('copy').querySelector('span').textContent='Copy';
  result.hidden=false;
  result.scrollIntoView({block:'nearest',behavior:reduce.matches?'instant':'smooth'});
}
$('copy').onclick=async()=>{
  const label=$('copy').querySelector('span');
  try {
    await navigator.clipboard.writeText($('reply').textContent);
    label.textContent='Copied';
  }catch{
    const range=document.createRange();range.selectNodeContents($('reply'));
    const selection=getSelection();selection.removeAllRanges();selection.addRange(range);
    label.textContent='Text selected';
  }
  setTimeout(()=>{label.textContent='Copy'},2000);
};
function renderPicker() {
  $('choices').replaceChildren();
  $('edit-form').hidden=true;
  $('write').hidden=false;
  $('custom-error').hidden=true;
  $('custom').value=examples.has(prompt.textContent)?'':prompt.textContent;
  for(const q of questions){
    const btn=create('button',q);
    if(q===prompt.textContent){
      btn.className='selected';btn.setAttribute('aria-current','true');
      btn.insertAdjacentHTML('beforeend','<svg aria-hidden="true"><use href="#check"/></svg>');
    }
    btn.onclick=()=>{
      if(prompt.textContent!==q) changeQuestion(q);
      $('picker').close();
    };
    $('choices').append(btn);
  }
}
$('write').onclick=()=>{
  $('edit-form').hidden=false;
  $('write').hidden=true;
  $('custom').focus();
};
$('edit-form').onsubmit=e=>{
  e.preventDefault();
  const value=$('custom').value.trim();
  if(!value||tokens(value).length>126){
    $('custom-error').hidden=false;
    $('custom-error').textContent=value?'Keep your question under 127 tokens.':'Enter an interview question.';
    return;
  }
  changeQuestion(value);
  $('picker').close();
  answer.focus();
};
function qty(){
  $('qty').hidden=!attempts.length;
  $('qty').textContent=attempts.length;
}
function renderHistory(){
  $('history-help').textContent=attempts.length?'Your last 10 attempts stay here until you refresh or clear this tab.':'Generate a follow-up to see your answers and compare them here.';
  $('attempts').replaceChildren();
  $('clear').hidden=!attempts.length;
  for (const rec of attempts){
    const row=create('article'), reuse=create('button','Review answer','link');
    row.append(create('h3',rec.question),create('p',rec.answer),create('strong',rec.follow),reuse);
    reuse.onclick=()=>{
      $('history').close();
      changeQuestion(rec.question);answer.value=rec.answer;update();
      showResponse(rec);
    };
    $('attempts').append(row);
  }
}
$('clear').onclick=()=>{
  attempts=[];qty();renderHistory();
};
for (const btn of document.querySelectorAll('[data-dialog]')){
  btn.onclick=()=>{
    const d=$(btn.dataset.dialog);
    if(d.id==='picker')renderPicker();
    if(d.id==='history')renderHistory();
    d.showModal();d.querySelector('.scroll').scrollTop=0;
  };
}
for(const d of document.querySelectorAll('dialog')){
  d.querySelector('[data-close]').onclick=()=>d.close();
  d.onclick=event=>{
    if(event.target!==d)return;
    const r=d.getBoundingClientRect();
    if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)d.close();
  };
}
// Streamlit component protocol. Only an explicit submission triggers inference.
// Keep drafts and history inside this tab across Streamlit reruns.
const host = window.location.origin;
function send(type, payload) {
  window.parent.postMessage({isStreamlitMessage:true,type,...payload}, host);
}
window.addEventListener('message', ({source,origin,data}) => {
  if(source!==window.parent || origin!==host || data?.type!=='streamlit:render') return;
  if(!ready) {
    ready=true;
    controls();
    send('streamlit:setFrameHeight',{height:window.innerHeight});
  }
  const reply=data.args?.response;
  if(!pending || !reply || reply.id!==pending.id) return;
  clearTimeout(timer);
  const input=pending;
  pending=null;
  busy=false;
  controls();
  if(reply.error) {showError(reply.error);return;}
  const rec={...input,follow:reply.follow,unknown:reply.unknown};
  attempts=[rec,...attempts].slice(0,10);
  qty();
  showResponse(rec);
});

function generate(event) {
  event.preventDefault();
  if(busy||!ready)return;
  if(!answer.value.trim()){
    showError('Type an answer or try an example first.');answer.focus();return;
  }
  if(count()>128){update();answer.focus();return;}
  busy=true;controls();showError();
  const id=Date.now().toString(36)+'-'+Math.random().toString(36).slice(2);
  pending={id,question:prompt.textContent,answer:answer.value.trim()};
  timer=setTimeout(()=>{
    busy=false;pending=null;controls();
    showError('The model took too long to respond. Please try again.');
  },60000);
  send('streamlit:setComponentValue',{value:pending,dataType:'json'});
}
$('practice').onsubmit=generate;
answer.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();$('practice').requestSubmit();}
});
update();
send('streamlit:componentReady',{apiVersion:1});
""",
    "mark.svg": r"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40">
 <defs><linearGradient id="a" x1="0" x2=".6" y2="1"><stop stop-color="#9475ff"/><stop offset="1" stop-color="#573ce7"/></linearGradient></defs>
 <path d="M21 8h9c5 0 9 4 9 9v8c0 3-1 5-3 7l1 4c.4 1.6-1 2.4-2.4 1.8L28 34h-8a9 9 0 0 1-9-9v-7z" fill="#a297ff"/>
 <path d="M2 13A10 10 0 0 1 12 3h10a10 10 0 0 1 10 10v6a10 10 0 0 1-10 10h-9l-8 5c-1.5.9-2.5.2-2-1.8L4.6 26A10 10 0 0 1 2 19Z" fill="url(#a)" stroke="white" stroke-width="1.7"/>
 <g fill="white"><circle cx="10" cy="16" r="2"/><circle cx="17" cy="16" r="2"/><circle cx="24" cy="16" r="2"/></g>
</svg>
""",
    "conversation.svg": r"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300" fill="none">
 <defs>
  <linearGradient id="deep" x1="0" y1="0" x2=".6" y2="1"><stop stop-color="#d8d8ff"/><stop offset=".4" stop-color="#9785ff"/><stop offset=".87" stop-color="#4b34dc"/><stop offset="1" stop-color="#301aa1"/></linearGradient>
  <linearGradient id="violet" x1=".1" y1="0" x2=".8" y2="1"><stop stop-color="#e2dffe"/><stop offset=".06" stop-color="#ad9cff"/><stop offset=".53" stop-color="#8165fa"/><stop offset=".95" stop-color="#5734de"/><stop offset="1" stop-color="#5636dc"/></linearGradient>
  <linearGradient id="edge" x1="0" x2=".25" y2="1"><stop stop-color="#eceaff"/><stop offset=".62" stop-color="#ab9cff"/><stop offset="1" stop-color="#7262e0"/></linearGradient>
  <linearGradient id="white" x1="0" y1="0" x2=".5" y2="1"><stop stop-color="white"/><stop offset=".5" stop-color="#f6f4ff"/><stop offset=".8" stop-color="#e4e3ff"/><stop offset="1" stop-color="#b8b3fe"/></linearGradient>
  <linearGradient id="dot" x1=".35" y1="0" x2=".5" y2="1"><stop stop-color="#a291ff"/><stop offset=".4" stop-color="#8063fd"/><stop offset="1" stop-color="#4e31c9"/></linearGradient>
  <radialGradient id="orb" cx=".27" cy=".19" r=".83"><stop stop-color="#f7f5ff"/><stop offset=".32" stop-color="#bab1ff"/><stop offset=".8" stop-color="#8973ff"/><stop offset="1" stop-color="#533cbe"/></radialGradient>
  <filter id="glow" x="-60%" y="-80%" width="220%" height="260%"><feGaussianBlur stdDeviation="19"/></filter>
  <filter id="shadow" x="-40%" y="-50%" width="200%" height="230%"><feGaussianBlur stdDeviation="9"/></filter>
  <filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2"/></filter>
  <path id="big" d="M47 0H122Q169 0 169 46V78Q169 122 124 122H80L48 146Q39 152 40 140L42 122Q0 119 0 80V46Q0 0 47 0Z"/>
  <path id="small" d="M38 0H94Q131 0 131 36V63Q131 96 102 100L106 118Q108 126 99 122L66 101H38Q0 101 0 64V37Q0 0 38 0Z"/>
  <g id="d">
   <circle cy="1.5" r="11" fill="#FFF" opacity=".8"/><circle cy="-1" r="10.6" fill="#a7a4f8"/>
   <circle r="10.1" fill="#4021ac"/><circle cx="-1" cy="-1.2" r="9.4" fill="url(#dot)"/>
  </g>
 </defs>
 <ellipse cx="218" cy="160" rx="120" ry="91" fill="#8866ff" filter="url(#glow)" opacity=".55"/>
 <g stroke="#bbb0ff" stroke-width="1" opacity=".25">
  <circle cx="210" cy="145" r="128"/><circle cx="210" cy="145" r="170"/><circle cx="210" cy="145" r="212"/>
 </g>
 <circle cx="100" cy="27" r="4.2" fill="#c9c0fc"/>
 <circle cx="359" cy="200" r="4" fill="#bbaeff" opacity=".75"/>
 <circle cx="81" cy="159" r="11.5" fill="url(#orb)"/>
 <circle cx="305" cy="55" r="8" fill="url(#orb)"/>
 <circle cx="128" cy="248" r="5" fill="url(#orb)"/>
 <g transform="translate(98 86) rotate(-13) skewX(-6)">
  <use href="#big" x="6" y="23" fill="#180057" opacity=".6" filter="url(#shadow)"/>
  <use href="#big" x="8" y="10" fill="#432d9f"/>
  <use href="#big" x="7" y="8" fill="url(#edge)" stroke="#b4a2ff" stroke-width="1"/>
  <use href="#big" x="3" y="4" fill="url(#edge)"/>
  <use href="#big" fill="url(#white)" stroke="#eeeaff" stroke-width="2"/>
  <use href="#big" transform="translate(3 4) scale(.966 .94)" stroke="white" opacity=".65" filter="url(#soft)" stroke-width="3"/>
  <use href="#d" x="49" y="60"/><use href="#d" x="84" y="60"/><use href="#d" x="119" y="60"/>
 </g>
 <g transform="translate(204 120) rotate(12) skewX(4)">
  <use href="#small" x="-6" y="14" fill="#17024e" opacity=".53" filter="url(#shadow)"/>
  <use href="#small" x="-6" y="8" fill="url(#deep)" stroke="#533ada" stroke-width="1"/>
  <use href="#small" x="-4" y="4" fill="url(#deep)"/>
  <use href="#small" fill="url(#violet)" stroke="#a99cff" stroke-width="1.6"/>
  <use href="#small" transform="translate(2 2) scale(.96 .945)" stroke="#d6ccff" stroke-width="3" filter="url(#soft)" opacity=".4"/>
  <path d="M32 42H98M32 64H78" stroke="#4226bc" stroke-width="10.6" stroke-linecap="round" opacity=".52" filter="url(#soft)"/>
  <path d="M32 39H98M32 61H78" stroke="url(#white)" stroke-width="9.3" stroke-linecap="round"/>
 </g>
</svg>
""",
    "OFL.txt": r"""Copyright 2014 The DM Sans Project Authors (https://github.com/googlefonts/dm-fonts)

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
https://scripts.sil.org/OFL


-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded, 
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
""",
}

# Subsetted DM Sans fonts. The SIL Open Font License is included in OFL.txt.
FONT_DATA = {
    "dm-400.woff": (
        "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"
        "BaxzAqtULcJukZUuYe+4eh77j0VR0jqiz4lfyTMqjZFnFs8q1jsCvefsU8wrfpYo/tyaZ2EhA/eLdZNy7kCF4okdzkeKFyrnLtfl"
        "sSuch7znwi5A9OeNShXHn1XzwGLTItxE8bOg+FzczFk558DUseEwZ+V/Lzd6cpTbsYM8rlpkPT+wXHyx5YD3gPQ4JzU8w7y8vNTs"
        "QjuduGbCc9ByySWWg9Jj0S7Wrh3cyEcjmBv8AGqQZSIFvRfyG82Z5wdcznevWqeDHLf6a+Sp09H15GeZDIYn/j+gdIiapPctPIfw"
        "4g7wpkPkAW/Sl6Feol+HPJdKs4JH8+yzxc/QzBeSO87Sdt55zxTTTHhHkrSZ0Qr6UZwP9fKCRs3eeOONtLm5t7c5I8lC/VpRuFiW"
        "3Mp2o72hwV4XidThbFJjMtH1gtst4LfdWFml11dVklMyrBcnfQBn3rhOzjlLlHcYnqus0auXaxQeJVdbyRjUKvha4KPrKzTlGi+n"
        "gYfHh/GI+P/LKvEdnl5+/gBR7Zc3A0cZo5HxBMz1Rr3AiDN8RUW5ZnscqesMekcFlkmhRArF5s83PwrlWefnKPWS4uCZOj/6heSV"
        "Z2kjOj8auVLS+YdoheK6M3X+4bzOT4LOn/6cOj/5KTo/hpyKkc+t82P/yzqvoEOokljyApmYnO9/k3X9MLyxounQQp3Pzs7Zcl4B"
        "9SFFncO2l9M9aAu9c67uWo5G6Z4oudP9OeTxL5LnvwGtMjUSeJxjYGRgYGRlSGFgZ0hgYGUA8pAAMwMjABOhAN0AAAAAAAAAABsA"
        "JwAzAD8ASwBXAGMAhwC+AOwA+AEbAUYBXAFoAXQBgAGMAaAB1gHwAfwCBwISAh0CKAJHAmICcQJ9ApkCsAK8Au4C+gMGAxIDHgNY"
        "A2QDhwOrA+UEEARZBGoEjgSaBKYEsgS+BNIE8AUMBSIFLgVEBYkFlQWhBa0FuQXFBdAGOwZzBqQGsAboBy0HZQdxB30HiQeVB7II"
        "IghGCGIIbgh5CIQIjwiaCKUIzAjmCPII/gk4CVwJaAmaCaYJsgm+CcoKAwoPCkcKfgq3CtILFwtlC4ULqQu1C8ELzQvZC+wMDAwk"
        "DDsMRwxTDGkMnAyoDNoNDA0+DU4NfA3CDd4OFw5iDnQOwg8NDxYPHw8oDzEPOQ9BD0kPUQ9fD24PfQ+ND54PxxAEEB0QHRAdEDMQ"
        "QBBMEFgQaBCFEKIQ3hEbETERTRFvEZERnxGsEbQRwRHOEdoR+xIbEmASpBK1EsUS0hLlEvgTCxMYEyUTPxNXE2cTdhOJE5YT3BQj"
        "FJoU8RUOFYcV4BYxFl0WahZ+FpcWuhb3F0UXlBfKGAYYMBhDGFAYaRiVGKgYuBjIGOEZCRkYGSsZUBm2GkgaYhp4GpIaqhrDGtoa"
        "9RsNGzMbVRuEG7Ib4RwQHEAcbxyeHMwdAx06HV8ddR2DHZEdoB3GHeoeCh4vHj0eSx5aHoAepB7EHuke8R7/HwwfLAABAAAABAEG"
        "Ldpna18PPPUAAwPoAAAAAOB5IHAAAAAA4K8yR//C/vwERwPHAAAABgACAAAAAAAAeJyl0lFIU1EYB/D/950VIoJRm621zNRdnW1j"
        "c1kicyqMtbxGFEZoQVERRVBR7imi196K6qGX6DkKCoKeeoqKkHoJenVBiSVFQjWkgvU/d4NgQ3po8ON/zu7Hud8952gPXL2F9pWY"
        "a8yDrHmNpOchx8/RpAPMeuupzJq7cLHoacZi5TN9t2P5gbAWWNNaZXYxH1WZ1Ug2aEKnTc2xJlet0X3eOK4p9nUVuQa30WZeYiN7"
        "dljn92xifQfSKzHXmeeR1wxSngt0mgYbySQCmuDaI8hjCVmUmCWsQqmyQF85znrzb5V5Wfae5eUE8uYi18/W7OVa9faj10vbh8Ue"
        "hCllbNUb2ClX0KnDGG7QiqD+QlCW+J0x9lYjs+jWNMckc0hzntL7SMogOnQUo7qH33wYET2KMZ3BDm3jnh3h/zMYwSuEZRxbKCRj"
        "CNTP5UHlo37iWT5F2MQQanjeDFh4gT48hg+zzPfYoNuZP5GztAVdFLc1chIZeYes6UaC3xm2eGYFnmXBnGLeREGK7L0IR+5hkrbJ"
        "EFzK4Al8cojOot3Cmyp5hhj1ix9xSksXHNzhuf3mPpH5ggmdQ5+63INxxE2INctc9wB6anfX1XWIqp819k4EuE/23l3GgE4hodPY"
        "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"
    ),
    "dm-700.woff": (
        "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"
        "Ae8B+wIGAhECHAInAkcCYQJwAnwCmAKvArsC7QL5AwUDEQMdA1YDYgOFA6kD4wQOBFgEaQSNBJkEpQSxBL0E0ATuBQgFHQUpBT8F"
        "hAWQBZwFqAW0BcAFywY2Bm4GnwarBuMHKAdgB2wHeAeEB5AHrQgdCEEIXQhpCHQIfwiKCJUIoAjHCOAI7Aj4CTIJVgliCZQJoAms"
        "CbgJxAn9CgkKQQp4CrEKzAsRC18LfguiC64LugvGC9IL5QwFDB0MNAxADEwMYQyTDJ8M0Q0DDTUNRQ1zDbkN1A4NDlgOag64DwMP"
        "DA8VDx4PJw8vDzcPPw9HD1UPZQ91D4UPlg+/D/wQFRAVEBUQKxA4EEQQUBBgEH0QmhDXERURKxFHEWkRixGZEaYRrhG6EcYR0hHz"
        "EhMSWBKcEq0SvhLLEt4S9BMKExgTJhNAE1gTaBN3E4sTmBPeFCUUnBTzFREVihXjFjQWYBZtFoEWmha9FvkXRxeXF80YCRgyGEUY"
        "URhqGJYYqRi5GMkY4hkKGRkZLBlRGbcaSRpiGngakBqoGsAa1xrwGwgbKhtKG3kbpxvVHAQcMxxiHJAcvhz1HSwdUR1nHXUdgx2S"
        "Hbgd3B38HiEeLx49Hkwech6WHrYe3B7kHvIe/x8fAAEAAAAEAQYbw3iNXw889QADA+gAAAAA4HkgcAAAAADgrzJH/8n+6ATWA9IA"
        "AQAGAAIAAAAAAAB4nKWSX0hTcRTHv+f8KsiZTRtXujU1I1rbvNqYLSqwbUwjG0F/qUQhwlqFBUIxhQiCHqKQBIMe6q2nkPLNxyhW"
        "1EtPBb0W9GD4EhQhw9v33q0eNqSHBh++57Cz7+/snKM2clqCtRJmjnqDNZ/h+Lxi/B5rdIBaSxw508Cad8hJ0GeDBN0fZNGLNYyw"
        "3mOdU8Fco36qYIJw6lgL21MdZc1opUavMx5Clx7HJp1FXx0vsd4swdbHaNNJNPmksVMPIrkS5jl1ChkdQcJnitwkp+uRcYT0GOJ6"
        "ERlpwS4JUAMISsD9Thb+5i3uF834cUbeImNm6V+ocpZetRzBZl+9Piok5CE1hO36BlmZQ7tewL46ehE0STTrXs53iL1VkQVsoV+I"
        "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"
    ),
}


if __name__ == "__main__":
    run_app()
