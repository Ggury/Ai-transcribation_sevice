from fastapi import FastAPI, HTTPException, Query
from redis import Redis
from rq import Queue
from rq.job import Job
import hashlib
from task import transcribe_func

app = FastAPI(title = "Audio Transcription")

redis_conn = Redis(host='redis', port=6379)

q = Queue(connection = redis_conn)

@app.get("/")
def health_check():
    return{"status": "online" , "message":"ready for transcription"}

@app.get("/results/{job_id}")
def get_result(job_id: str):
    try:
        job = Job.fetch(job_id, connection = redis_conn)
        if job.is_finished:
            return{
                "job_id":job_id,
                "status": "completed",
                "transcription":job.result
            }
        else:
            return {
                "job_id":job_id,
                "status": job.get_status(),
                "message": "try_later"
            }
    except Exception as e:
        return{"error": "Job ID not found", "details": str(e)}
@app.post("/transcribe")
def transcribe(file_path:str, callback_url: str = None, model_size : str = "medium", device : str = "cpu"):
    if not file_path.endswith((".mp3", ".wav", ".mp4")):
        raise HTTPException(status_code=400, detail="wrong file format")
    
    cache_key = f"{model_size}:{file_path}"
    cached_res = redis_conn.get(cache_key)
    if cached_res:
        return {"status":"completed", "job_id":"cached", "transcription": cached_res.decode('utf-8'), "message": "loaded from cache"}


    try:
        job = q.enqueue(transcribe_func, file_path, callback_url = callback_url, model_size = model_size, device = device, job_timeout=600)
        return {"status": "queued","job_id": job.get_id(), "message": "File added to queue"}
    except Exception as e:
        raise HTTPException(status_code = 503, detail = "Sevise unavaliable")