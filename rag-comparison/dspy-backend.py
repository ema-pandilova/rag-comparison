import os
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

import dspy

from get_embedding_function import get_embedding_function
from langchain_chroma import Chroma
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

host = os.getenv("UVICORN_HOST")
port = int(os.getenv("UVICORN_PORT"))

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """You are a respectful and honest assistant. You must answer the user's 
questions and demands using **ONLY** the provided context. If you don't know the answer, or the questions or sentences 
the user asks are out of the context, just say you don't know. 
Don't try to make up an answer.

Context:
{context}

Question:
{question}
"""

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Request(BaseModel):
    message: str


class ActionResponse(BaseModel):
    response: str
    state: str


lm = dspy.LM(model="gpt-4o", temperature=0)
dspy.configure(lm=lm)


class RAGQuery(dspy.Signature):
    context = dspy.InputField()
    question = dspy.InputField()
    answer = dspy.OutputField()


class RAGModel(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predictor = dspy.Predict(RAGQuery)

    def forward(self, context, question):
        return self.predictor(context=context, question=question)


rag_model = RAGModel()


def query_rag(query_text: str):
    embedding_function = get_embedding_function()
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embedding_function,
    )

    results = db.similarity_search_with_score(query_text, k=3)

    if not results:
        return "I don't know."

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])

    return generate_response(context_text, query_text)


def generate_response(context, question):
    try:
        response = rag_model(context=context, question=question)
        return response.answer if response.answer else "I don't know."
    except Exception as e:
        return f"Error: No valid response. {str(e)}"


@app.post("/chatbot/dspy/messages")
def send_message(message: Request):
    response = query_rag(message.message)
    return {"response": response, "state": "ACTIVE"}


if __name__ == "__main__":
    uvicorn.run(app, host=host, port=port)
