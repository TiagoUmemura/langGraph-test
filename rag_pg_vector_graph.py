import os
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

# Initialize LLM (Groq) and local embedding model once at startup
llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5", local_files_only=True)

DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/mydb")

# Helper to seed sample data once
def seed_docs():
    sample_docs = [
        "Refund policy: Customers can request a full refund within 30 days of purchase.",
        "Shipping policy: Standard shipping takes 3 to 5 business days across Brazil.",
        "Support hours: Live chat is available Monday to Friday from 9 AM to 6 PM BRT.",
    ]
    with psycopg.connect(DB_URL) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents")
            if cur.fetchone()[0] == 0:
                vectors = embedder.encode(sample_docs, normalize_embeddings=True)
                for text, vec in zip(sample_docs, vectors):
                    cur.execute(
                        "INSERT INTO documents (content, embedding) VALUES (%s, %s)",
                        (text, vec),
                    )
        conn.commit()

# 1. Define the State
class State(TypedDict):
    question: str
    context: list[str]
    answer: str

# 2. Real RAG Retrieval Node using PostgreSQL pgvector
def retrieve_docs(state: State) -> dict:
    query_vec = embedder.encode(state["question"], normalize_embeddings=True)

    # Always return the single closest match for simplicity; in production, you might return top-k matches
    with psycopg.connect(DB_URL) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            # `<=>` is cosine distance in pgvector (smaller = closer match)
            cur.execute(
                """
                SELECT content
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT 1
                """,
                (query_vec.tolist(),),
            )
            rows = cur.fetchall()

    matched = [row[0] for row in rows]
    return {"context": matched or ["No matching documents found."]}

# 3. Generation Node
def generate_answer(state: State) -> dict:
    formatted_context = "\n".join(f"- {chunk}" for chunk in state["context"])
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{formatted_context}\n\n"
        f"Question: {state['question']}"
    )
    response = llm.invoke(prompt)
    return {"answer": response.content}

# 4. Build and compile the Graph
builder = StateGraph(State)
builder.add_node("retrieve", retrieve_docs)
builder.add_node("generate", generate_answer)

# Call retrieve_docs first, then generate_answer, and finally end the graph
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

graph = builder.compile()

# 5. Run it
if __name__ == "__main__":
    seed_docs()
    # Run the graph with a sample question
    result = graph.invoke({
        "question": "How long do I have to ask for my money back?",
        "context": [],
        "answer": "",
    })
    print("Retrieved:", result["context"])
    print("Answer:", result["answer"])