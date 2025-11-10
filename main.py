# main.py
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
import asyncio


# --- Load precomputed FAISS index ---
print("🔹 Loading FAISS index and embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# The folder where index.faiss and index.pkl are stored
db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
print("✅ FAISS index loaded successfully!")

# --- Initialize Ollama Mistral ---
llm = OllamaLLM(model="mistral", callbacks=[StreamingStdOutCallbackHandler()])
llm.invoke("Say hello")  # warms up model

# --- Interactive query loop ---
print("\nPDF Q&A ready! Type your question (or 'exit' to quit):")
while True:
    query = input("\nQuestion: ")
    if query.lower() in ["exit", "quit"]:
        break

    # Retrieve relevant chunks
    retrieved_docs = db.similarity_search(query, k=10)
    print (f"retrieved_docs",retrieved_docs)
    context = " ".join([d.page_content for d in retrieved_docs])

    # Ask Ollama Mistral
    prompt = f"Answer this question based on context: {context}\nQuestion: {query}"
    answer = llm.invoke(prompt)

    print("\nAnswer:\n", answer)
