from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from huggingface_hub import InferenceClient
import os
import logging
from dotenv import load_dotenv
load_dotenv()


# Setup logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Allow frontend dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

HF_MODEL = os.getenv("HF_MODEL", "nlptown/bert-base-multilingual-uncased-sentiment")
HF_API_TOKEN = os.getenv("HF_API_TOKEN")
client = InferenceClient(provider="hf-inference", api_key=HF_API_TOKEN)

@app.post("/analyze-chat/")
async def analyze_chat(file: UploadFile = File(...)):
    content = await file.read()
    text = content.decode("utf-8")
    logger.info(f"Received file with {len(text)} characters for analysis.")
    logger.info(f"Sending request to Hugging Face model: {HF_MODEL}")
    try:
        result = client.text_classification(text, model=HF_MODEL)
        logger.info(f"HF response: {result}")
        return {"result": result}
    except Exception as e:
        logger.error(f"Error during inference: {e}")
        return {"error": str(e)}
