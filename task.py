import requests
import time
import os
import subprocess as subprocess
import numpy as np
from redis import Redis
from faster_whisper import WhisperModel

redis_conn = Redis(host='redis', port = 6379)

CALLBACK_URL = os.getenv("CALLBACK_URL", "http://web:8000/")
model = WhisperModel("medium", device = "cuda", compute_type= "int8", download_root="./models_cache")

def transcribe_func(file_path, callback_url = None, model_size:str = "medium", device = "cpu"):
    target_url = CALLBACK_URL or callback_url
    print(target_url)
    model = WhisperModel(model_size, device = device, compute_type= "int8", download_root="./models_cache")
    try:
        text = []
        for chunk in preprocessing(file_path=file_path):
        
            segments, _ = model.transcribe(chunk, language="ru")
            text.append( "".join(seg.text for seg in segments))
        final_text = " ".join(text)
        #print(f"Транскрибация завершена: {final_text[:50]}... ---")
        cache_key = f"{model_size}:{file_path}"
        redis_conn.setex(cache_key, 600, final_text)
        try:
            requests.post(target_url,json={"status":"completed", "transcription": final_text}, timeout= 5)
        except Exception as e_clbck:
            print(f"Transcription completed succesfully, but Callback_URL is not avaliable: {e_clbck} Transcription text: {final_text}")
        return final_text
    except Exception as e:
        error_message = f"Transcribtion error: {str(e)}" 
        try:
            requests.post(target_url, json={"error": str(e)})
        except Exception as e_clbck:
            print(f"Callback URL is nt avliable: {e_clbck}. Error: {e}")
        return {"error": error_message, "status": "failed"}

def preprocessing(file_path):
    window_sec: float = 20.0
    sample_rate: int = 16000
    window_samples = int(sample_rate * window_sec)
    chunk_bytes: int = 4096
    audio_filters = "adeclick, afftdn, highpass=f=100, lowpass=4000,  loudnorm, atempo=0.9"
    command = [
        'ffmpeg',
        '-i', file_path,
        '-vn',
        '-af', audio_filters,
        '-f', 's16le',
        '-acodec', 'pcm_s16le',
        '-ar', '16000',     
        '-ac', '1',
        '-'                 
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr= subprocess.DEVNULL)


    buffer = np.empty(0, dtype=np.float32)

    try:
            while True:
                raw = process.stdout.read(chunk_bytes)
                if not raw:
                    break

                audio = (
                    np.frombuffer(raw, dtype=np.int16)
                    .astype(np.float32)
                    / 32768.0
                )

                buffer = np.concatenate((buffer, audio))

                while len(buffer) >= window_samples:
                    yield buffer[:window_samples]
                    buffer = buffer[window_samples:]
            if len(buffer) > 0:
                yield buffer

    finally:
        process.stdout.close()
        process.wait()