import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/analyze"

st.set_page_config(page_title="OmniSense-EVA", layout="wide")
st.title("OmniSense-EVA — Multimodal Assistive AI")

tab1, tab2, tab3 = st.tabs(["🧑‍🦯 Blind Assist", "🧏 Deaf Assist", "🎓 Student Assist"])

def call_api(mode: str, image_file, audio_file, question: str):
    files = {}
    data = {"mode": mode, "question": question}

    if image_file is not None:
        files["image"] = (image_file.name, image_file.getvalue(), image_file.type)

    if audio_file is not None:
        files["audio"] = (audio_file.name, audio_file.getvalue(), audio_file.type)

    r = requests.post(API_URL, data=data, files=files, timeout=300)
    if r.ok:
        return r.json()
    return {"error": r.text}

# -------------------- Blind Assist --------------------
with tab1:
    st.subheader("Blind Assist: Image + Voice Question → Spoken Answer")
    col1, col2 = st.columns(2)

    with col1:
        image = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"], key="blind_img")
        audio = st.file_uploader("Upload Audio (wav/mp3/m4a)", type=["wav", "mp3", "m4a"], key="blind_aud")
        question = st.text_input("Optional Question (or use audio ASR)", key="blind_q")

        if st.button("Analyze (Blind Assist)"):
            result = call_api("blind", image, audio, question)
            st.session_state["blind_result"] = result

    with col2:
        st.subheader("Output")
        result = st.session_state.get("blind_result")
        if not result:
            st.info("Upload image/audio and click analyze.")
        else:
            if "error" in result:
                st.error(result["error"])
            else:
                st.write("✅ **Answer:**", result["answer"])
                st.write("🎯 **Confidence:**", result["confidence"])
                st.write("🧾 **Evidence:**")
                st.json(result["evidence"])
                st.caption(f"TTS file path: {result.get('tts_audio_path')}")

# -------------------- Deaf Assist --------------------
with tab2:
    st.subheader("Deaf Assist: Audio → Text Alert")
    col1, col2 = st.columns(2)

    with col1:
        audio = st.file_uploader("Upload Audio (wav recommended)", type=["wav", "mp3", "m4a"], key="deaf_aud")
        if st.button("Analyze (Deaf Assist)"):
            result = call_api("deaf", None, audio, "")
            st.session_state["deaf_result"] = result

    with col2:
        st.subheader("Output")
        result = st.session_state.get("deaf_result")
        if not result:
            st.info("Upload audio and click analyze.")
        else:
            if "error" in result:
                st.error(result["error"])
            else:
                st.write("✅ **Alert:**", result["answer"])
                st.write("🎯 **Confidence:**", result["confidence"])
                st.write("🧾 **Evidence:**")
                st.json(result["evidence"])

# -------------------- Student Assist --------------------
with tab3:
    st.subheader("Student Assist: Equation Image + Question → Explanation + TTS")
    col1, col2 = st.columns(2)

    with col1:
        image = st.file_uploader("Upload Equation Image", type=["jpg", "jpeg", "png"], key="stud_img")
        audio = st.file_uploader("Upload Audio Question (optional)", type=["wav", "mp3", "m4a"], key="stud_aud")
        question = st.text_input("Question (optional)", key="stud_q")

        if st.button("Analyze (Student Assist)"):
            result = call_api("student", image, audio, question)
            st.session_state["stud_result"] = result

    with col2:
        st.subheader("Output")
        result = st.session_state.get("stud_result")
        if not result:
            st.info("Upload equation image and click analyze.")
        else:
            if "error" in result:
                st.error(result["error"])
            else:
                st.write("✅ **Answer:**", result["answer"])
                st.write("🎯 **Confidence:**", result["confidence"])
                st.write("🧾 **Evidence:**")
                st.json(result["evidence"])
                st.caption(f"TTS file path: {result.get('tts_audio_path')}")