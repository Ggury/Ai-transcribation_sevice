import streamlit as st
import requests
import time
st.set_page_config(page_title = "AI transcription service")
st.title("Audio/vido transcription")

file_path = st.text_input("Add path to file inside container:", "/app/download_16.mp4")
callback_url = st.text_input("Callback URL. If empty using default Callback URL (http://internal-stub/error)")
model_options = {"Fast": "tiny", "Base": "base", "medium":"medium", "Large":"large-v3"}
device_options = {"cpu":"cpu", "gpu":"cuda"}
selected_model_size = st.sidebar.selectbox("Model size", options = list(model_options.keys()), index = 2)
selected_device = st.sidebar.selectbox("Device", options = list(device_options.keys()), index = 1)
st.sidebar.info(f"Using model: {selected_model_size} on {selected_device}")
model_size = model_options[selected_model_size]
device = device_options[selected_device]
@st.cache_data(ttl=600)
def get_transcription(job_id):
    resp = requests.get(f"http://web:8000/results/{job_id}")
    print(resp.json())
    if resp.json().get("status") in ("completed", "failed"):
        return resp.json()
    return None

if st.button("Start"):
    with st.spinner("Putting task to queue"):
        try:
            params = {"file_path": file_path,
                      "model_size": model_size,
                      "device": device}
            if callback_url:
                params["callback_url"] = callback_url
            response = requests.post(f"http://web:8000/transcribe", params= params)
            job_id = response.json()["job_id"]
            st.info("Task in queue")
            status_area = st.empty()
            if job_id == "cached":
                status_area.success("Transcription found in cache")
                st.text_area(f"Text: {response.json().get('transcription')}", height = 500)
            else:
                while True:
                    cached_data = get_transcription(job_id=job_id)
                    if cached_data:
                        data = cached_data
                    else:
                        res_resp = requests.get(f"http://web:8000/results/{job_id}")
                        data = res_resp.json()
                    status = data.get("status")
                    if status == "completed":
                        status_area.success("Success")
                        st.text_area(f"Text: {data.get('transcription')}", height = 500)
                        break
                    if status == "failed":
                        status_area.error("Task Failed")
                        break
                    else:
                        status_area.warning(f"Status: {status}")
                    time.sleep(2)
        except Exception as e:
            st.error(f"Call to Worker failed: {e}")