import os
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

# Load variables from .env into os.environ
load_dotenv()

# Initialize the LLM using the Groq API key from .env
llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

# Simulated knowledge base (replace with pgvector / Qdrant in production)
DOCS = [
    "Refund policy: Customers can request a full refund within 30 days of purchase.",
    "Shipping policy: Standard shipping takes 3 to 5 business days across Brazil.",
    "Support hours: Live chat is available Monday to Friday from 9 AM to 6 PM BRT.",
]

# 1. Define the State (shared data passed between nodes)
class State(TypedDict):
    question: str
    context: list[str]
    ai_answer: str

# 2. Define a Node (takes current state, returns fields to update)
# 2. Retrieval Node: fetches relevant chunks and writes them to `state["context"]`
# The "R" (Retrieval) — retrieve_docs
# What it does: Takes the user's question, searches your external data (DOCS), 
# and saves only the matching pieces into state["context"].
# In production: This single function is where your PostgreSQL pgvector + BM25 hybrid search and reranker live.

def retrieve_docs(state: State) -> dict:
    query_words = set(state["question"].lower().split())
    # Simple keyword overlap for demo; swap with hybrid vector + BM25 search
    matched = [
        doc for doc in DOCS
        if query_words & set(doc.lower().replace(":", "").split())
    ]
    return {"context": matched or ["No matching documents found."]}

# 3. Generation Node: reads `context` + `question` and calls the LLM
# "AG" (Augmented Generation) — inside generate_answer
# What it does: Injects (augments) the retrieved context directly into the prompt alongside 
# the user's question, and instructs the LLM to rely strictly on those facts 
# instead of guessing from training memory.

def generate_answer(state: State) -> dict:
    formatted_context = "\n".join(f"- {chunk}" for chunk in state["context"])
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{formatted_context}\n\n"
        f"Question: {state['question']}"
    )
    response = llm.invoke(prompt)
    return {"ai_answer": response.content}

# 4. Build and compile the Graph: START -> retrieve -> generate -> END
builder = StateGraph(State)
builder.add_node("retrieve", retrieve_docs)
builder.add_node("generate", generate_answer)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

graph = builder.compile()

# 5. Run it
result = graph.invoke({
    "question": "How many days do I have to ask for a refund?",
    "context": [],
    "ai_answer": "",
})
print("Retrieved:", result["context"])
print("Answer:", result["ai_answer"])

# Output:
# Retrieved: ['Refund policy: Customers can request a full refund within 30 days of purchase.', 'Shipping policy: Standard shipping takes 3 to 5 business days across Brazil.', 'Support hours: Live chat is available Monday to Friday from 9 AM to 6 PM BRT.']
# Answer: You have 30 days to request a refund.