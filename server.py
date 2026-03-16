from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_logic import RAGLogic
from llm_client import LLMClient
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(title="Product RAG Chatbot API")

# Initialize RAG and LLM components
# These are initialized once on startup
DATA_FILE = "products_100_unique_xlsx_file.json"
rag = RAGLogic(DATA_FILE)
llm = LLMClient()

@app.on_event("startup")
async def startup_event():
    print("Initializing RAG index...")
    try:
        rag.load_data()
        rag.build_index()
        print("RAG index ready.")
    except Exception as e:
        print(f"Error during startup: {e}")

class ChatRequest(BaseModel):
    query: str
    data: list[dict] | None = None

from typing import Union

class ChatResponse(BaseModel):
    message: str
    data: list[dict]

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: Union[ChatRequest, list[dict]]):
    """
    Endpoint to interact with the RAG chatbot.
    Accepts standard ChatRequest JSON or a raw list of product objects.
    """
    try:
        import json
        current_query = "What are the details of these items?"
        current_data = None
        
        if isinstance(request, list):
            current_data = request
            print(f"Received raw JSON list with {len(current_data)} items.")
        else:
            current_query = request.query
            current_data = request.data
            
            # Check if query string itself is a JSON list
            if current_query.strip().startswith("[") or current_query.strip().startswith("{"):
                try:
                    parsed = json.loads(current_query)
                    if isinstance(parsed, (list, dict)):
                        current_data = [parsed] if isinstance(parsed, dict) else parsed
                        current_query = "What are the details of these items?"
                except:
                    pass
        
        # If data is provided (either in request.data or extracted from query)
        if current_data:
            print(f"Processing items from request...")
            # Use provided data as context (limit to 10 for safety)
            context = [json.dumps(item, separators=(',', ':')) for item in current_data[:10]]
        else:
            # 1. Retrieve relevant context from the FAISS index
            k_value = 10
            query_lower = current_query.lower()
            if "all" in query_lower:
                k_value = 25 # Cap at 25 to avoid Groq TPM limits (Error 413)
            
            context_data = rag.retrieve(current_query, k=k_value)
            # Pass context as compact JSON strings to minimize tokens
            context = [json.dumps(item, separators=(',', ':')) for item in context_data]
        
        # 2. Generate response using LLM (Groq)
        llm_response = llm.generate_response(current_query, context)
        
        try:
            # Parse the LLM's JSON output
            parsed_res = json.loads(llm_response)
            return ChatResponse(
                message=parsed_res.get("message", ""),
                data=parsed_res.get("results", [])
            )
        except:
            # Fallback if LLM doesn't return valid JSON
            return ChatResponse(
                message=llm_response,
                data=[]
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "data_file": DATA_FILE}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
