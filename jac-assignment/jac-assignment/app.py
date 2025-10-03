# app.py — FastAPI service using Jac + Gemini
import os
import jaclang                      # enables importing .jac modules
from service_lib import greet

from fastapi import FastAPI, Body, HTTPException
import google.generativeai as genai

# --- Gemini setup ---
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY not set")

# Use a known-good model; allow override via env if desired
model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash-latest")

genai.configure(api_key=api_key)
model = genai.GenerativeModel(model_name)

app = FastAPI()

@app.get("/greet", summary="Greet Endpoint")
def greet_endpoint(name: str = "World"):
    return {"message": greet(name)}

@app.post("/summarize", summary="AI Summarize")
def summarize_endpoint(payload: dict = Body(...)):
    text = (payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Provide 'text' in JSON body.")
    try:
        resp = model.generate_content(
            f"Summarize in 1–2 concise sentences:\n\n{text}"
        )
        return {"summary": (resp.text or "").strip()}
    except Exception as e:
        # Surface a concise error to the client
        raise HTTPException(status_code=500, detail=f"Gemini error: {e}")
