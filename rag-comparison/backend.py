import os
import uvicorn

from fastapi import FastAPI, HTTPException, Request as FastAPIRequest
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from get_embedding_function import get_embedding_function
from langchain_chroma import Chroma
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

host = os.getenv("UVICORN_HOST")
port = int(os.getenv("UVICORN_PORT"))

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

MAX_HISTORY_SIZE = 10
CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the questions **ONLY** related to cybersecurity based on the following context:

{context}

Answer the question based on the above context: {question}

--- Chat History ---
{history}
"""

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

session_store = {}


class Request(BaseModel):
    message: str


class ActionResponse(BaseModel):
    response: str
    state: str


def get_chat_history(session_id: str):
    if session_id not in session_store:
        session_store[session_id] = []
    return session_store[session_id]


def update_chat_history(session_id: str, new_message):
    chat_history = get_chat_history(session_id)
    chat_history.append(new_message)
    session_store[session_id] = chat_history


def query_rag(query_text: str, session_id: str):
    # Prepare the DB
    embedding_function = get_embedding_function()
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embedding_function,
    )

    # Search the DB
    results = db.similarity_search_with_score(query_text, k=3)

    update_chat_history(session_id, HumanMessage(content=query_text))

    chat_history = get_chat_history(session_id)
    if len(chat_history) > MAX_HISTORY_SIZE:
        chat_history.pop(0)
        session_store[session_id] = chat_history

    if not results:
        return "I don't know"

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    history_text = "\n".join(
        [f"Human: {msg.content}" if isinstance(msg, HumanMessage) else f"AI: {msg.content}" for msg in chat_history])

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text, history=history_text)

    return generate_response(prompt, session_id)


def generate_response(prompt, session_id):
    try:
        model = ChatOpenAI(model="gpt-4o", temperature=0.2)
        response = model.invoke([{"role": "system", "content": prompt}])

        update_chat_history(session_id, AIMessage(content=response.content))

        return response
    except Exception:
        return "Error: No valid response. Check OpenAI API or configure local model."


def get_session_id(request: FastAPIRequest):
    session_id = request.headers.get("session_id")
    if not session_id:
        raise HTTPException(status_code=400, detail="Session ID is required")
    return session_id


@app.post("/chatbot/messages")
def send_message(message: Request, request: FastAPIRequest):
    session_id = get_session_id(request)
    response = query_rag(message.message, session_id)
    return {"response": response.content, "state": "ACTIVE"}


if __name__ == "__main__":
    uvicorn.run(app, host=host, port=port)
