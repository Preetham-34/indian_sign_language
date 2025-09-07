import os, time
from datetime import datetime
import cv2, gradio as gr, numpy as np
from dotenv import load_dotenv
from src.models.factory import Models
from src.notify.telegram import send_telegram_message
from src.storage.db import insert_alert, recent_alerts

load_dotenv()
ALERT_COOLDOWN_SEC = int(os.getenv("ALERT_COOLDOWN_SEC", "20"))
EMERGENCY_THRESHOLD = float(os.getenv("EMERGENCY_THRESHOLD", "0.75"))
MOCK_MODE = os.getenv("MOCK_MODE", "true").lower() in ("1","true","yes","y")
MODELS = Models(mock=MOCK_MODE)

def overlay(img, text):
    out = img.copy()
    cv2.rectangle(out, (0,0), (out.shape[1], 40), (0,0,0), -1)
    cv2.putText(out, text, (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
    return out

def process_frame(frame, state, alerts_enabled, threshold):
    if state is None:
        state = {"sentence":"", "last_alert_ts":0.0, "alerts_log":""}
    if frame is None:
        return None, "", 0.0, state["sentence"], state["alerts_log"], state
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    lms = MODELS.landmarks(bgr)
    word, conf = MODELS.gesture(lms if lms is not None else bgr)
    if conf >= 0.85 and word:
        state["sentence"] = (state["sentence"] + " " + word).strip()
    emer_cls, emer_score = MODELS.emergency(bgr)
    now = time.time()
    if alerts_enabled and emer_cls!="none" and emer_score>=threshold and (now - state["last_alert_ts"]) > ALERT_COOLDOWN_SEC:
        snippet = state["sentence"] or word
        msg = f"Emergency '{emer_cls}' detected (score={emer_score:.2f}). Msg: {snippet}."
        ok, info = send_telegram_message(msg)
        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        insert_alert(ts, emer_cls, float(emer_score), ok, "telegram", msg)
        state["last_alert_ts"] = now
        state["alerts_log"] = f"{ts}Z: {msg} | ok={ok}\n" + state["alerts_log"]
    text = f"{word} ({conf:.2f}) | {'ALERT: '+emer_cls if emer_cls!='none' and emer_score>=threshold else ''}"
    out = overlay(frame, text)
    return out, word, float(conf), state["sentence"], state["alerts_log"], state

def refine_sentence(state):
    tokens = state.get("sentence","").split()
    refined = MODELS.sentence(tokens)
    state["sentence"] = refined
    return refined, state

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# ISL → Text (Gradio) — Free build")
    with gr.Row():
        with gr.Column(scale=2):
            cam = gr.Image(sources=["webcam"], streaming=True, shape=(480, 640), label="Live Webcam")
            out_img = gr.Image(label="Live (overlay)")
        with gr.Column(scale=1):
            alerts_enabled = gr.Checkbox(label="Enable Telegram alerts", value=False)
            threshold = gr.Slider(0.5, 0.95, value=EMERGENCY_THRESHOLD, step=0.01, label="Emergency threshold")
            word = gr.Textbox(label="Top-1 sign")
            conf = gr.Number(label="Confidence")
            sentence = gr.Textbox(label="Sentence", lines=4)
            refine_btn = gr.Button("Refine sentence (T5)")
            alerts_box = gr.Textbox(label="Alerts (recent)", lines=10, value="\n".join(recent_alerts()))

    state = gr.State({"sentence":"", "last_alert_ts":0.0, "alerts_log":""})
    cam.stream(process_frame, inputs=[cam, state, alerts_enabled, threshold], outputs=[out_img, word, conf, sentence, alerts_box, state], concurrency_limit=1)
    refine_btn.click(refine_sentence, inputs=[state], outputs=[sentence, state])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
