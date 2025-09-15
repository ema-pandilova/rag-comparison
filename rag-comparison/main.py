import os
import uvicorn
from fastapi import FastAPI, HTTPException, Request as FastAPIRequest
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from get_embedding_function import get_embedding_function
from langchain_chroma import Chroma

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

host = os.getenv("UVICORN_HOST", "127.0.0.1")
port = int(os.getenv("UVICORN_PORT", "8000"))
CHROMA_PATH = "chroma"
RAG_MODE = os.getenv(
    "RAG_MODE", "regular"
)  # either 'regular', 'dspy', 'llama', or 'deepseek'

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


def load_db():
    return Chroma(
        persist_directory=CHROMA_PATH, embedding_function=get_embedding_function()
    )


def retrieve_context(query_text: str, k: int = 3):
    db = load_db()
    results = db.similarity_search_with_score(query_text, k=k)
    if not results:
        return None
    return "\n\n---\n\n".join([doc.page_content for doc, _ in results])


if RAG_MODE == "regular":
    print("[INFO] Using REGULAR (GPT) mode")
    from langchain.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, AIMessage

    MAX_HISTORY_SIZE = 10
    session_store = {}

    def get_session_id(request: FastAPIRequest):
        session_id = request.headers.get("session_id")
        if not session_id:
            raise HTTPException(status_code=400, detail="Session ID is required")
        return session_id

    def get_chat_history(session_id: str):
        return session_store.setdefault(session_id, [])

    def update_chat_history(session_id: str, message):
        history = get_chat_history(session_id)
        history.append(message)
        if len(history) > MAX_HISTORY_SIZE:
            history.pop(0)
        session_store[session_id] = history

    def build_messages(context: str, query_text: str, history: list):
        return [
            {
                "role": "system",
                "content": (
                    "You are a respectful and honest **cybersecurity expert**. "
                    "You must answer the user's"
                    "questions and demands using **ONLY** the provided context. If you don't know the answer, just say you don't know."
                    "Don't try to make up an answer."
                ),
            },
            *[
                {
                    "role": "user" if isinstance(msg, HumanMessage) else "assistant",
                    "content": msg.content,
                }
                for msg in history
            ],
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query_text}",
            },
        ]

    model = ChatOpenAI(model="gpt-4o", temperature=0.1)

    @app.post("/chatbot/messages")
    def chatbot_regular(message: Request, request: FastAPIRequest):
        session_id = get_session_id(request)
        update_chat_history(session_id, HumanMessage(content=message.message))

        context = retrieve_context(message.message)
        history = get_chat_history(session_id)
        prompt_messages = build_messages(
            context or "No additional context found.", message.message, history
        )

        try:
            response = model.invoke(prompt_messages)
            update_chat_history(session_id, AIMessage(content=response.content))
            return {"response": response.content, "state": "ACTIVE"}
        except Exception as e:
            return {"response": f"Error: {str(e)}", "state": "ERROR"}

elif RAG_MODE == "dspy":
    import dspy

    PROMPT_TEMPLATE = """You are a respectful and honest **cybersecurity expert**. You must answer the user's
    questions and demands using **ONLY** the provided context. If you don't know the answer, just say you don't know.
    Don't try to make up an answer.

    Context:
    {context}

    Question:
    {question}
    """
    
    DSPY_MODEL_NAME = os.getenv("DSPY_MODEL_NAME", "gpt-4o")
    BASE_URL = "https://llama3.finki.ukim.mk" if DSPY_MODEL_NAME in ["llama3.3:70b", "deepseek-r1:70b"] else None

    if DSPY_MODEL_NAME in ["llama3.3:70b", "deepseek-r1:70b"]:
        model_str = f"ollama/{DSPY_MODEL_NAME}"
        print(f"[INFO] DSPy using Ollama model: {model_str}")
        dspy.configure(
            lm=dspy.LM(
                model=model_str,
                api_base="https://llama3.finki.ukim.mk",
                temperature=0.1,
            )
        )
    else:
        model_str = f"openai/{DSPY_MODEL_NAME}"
        print(f"[INFO] DSPy using OpenAI model: {model_str}")
        dspy.configure(
            lm=dspy.LM(
                model=model_str,
                temperature=0.1,
            )
        )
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

    def generate_response(context, question):
        try:
            response = rag_model(context=context, question=question)
            return (
                response.answer
                if response.answer
                else "That question is outside of my area of expertise."
            )
        except Exception as e:
            return f"Error: {str(e)}"

    @app.post("/chatbot/messages")
    def chatbot_dspy(message: Request):
        context = retrieve_context(message.message)
        if not context:
            return {
                "response": "That question is outside of my area of expertise.",
                "state": "ACTIVE",
            }
        response = generate_response(context, message.message)
        return {"response": response, "state": "ACTIVE"}

elif RAG_MODE in ["llama", "deepseek"]:
    print(f"[INFO] Using OLLAMA mode: {RAG_MODE.upper()}")
    from langchain_community.llms import Ollama

    model_name = {"llama": "llama3.3:70b", "deepseek": "deepseek-r1:70b"}[RAG_MODE]

    model = Ollama(
        model=model_name,
        base_url="https://llama3.finki.ukim.mk",
        temperature=0.1,
    )

    @app.post("/chatbot/messages")
    def chatbot_ollama(message: Request):
        context = retrieve_context(message.message)
        if not context:
            return {
                "response": "That question is outside of my area of expertise.",
                "state": "ACTIVE",
            }

        prompt = (
            "You are a helpful, respectful, and honest cybersecurity assistant.\n"
            "You must answer the user's question using **only** the information from the CONTEXT below.\n"
            "Do not guess or fabricate answers. If the context is insufficient, politely say so.\n"
            "\n"
            "CONTEXT:\n"
            f"{context}\n\n"
            "USER QUESTION:\n"
            f"{message.message}\n\n"
            "YOUR RESPONSE:"
        )

        try:
            response = model.invoke(prompt)
            return {"response": response, "state": "ACTIVE"}
        except Exception as e:
            return {"response": f"Error: {str(e)}", "state": "ERROR"}

else:
    raise ValueError(
        f"Invalid RAG_MODE '{RAG_MODE}'. Choose 'regular', 'dspy', 'llama', or 'deepseek'."
    )


if __name__ == "__main__":
    uvicorn.run(app, host=host, port=port)
