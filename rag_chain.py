import os

from dotenv import load_dotenv
from langchain.chains import RetrievalQA
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

DB_FAISS_PATH = "faiss_index"
DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PROMPT_TEMPLATE = """Answer the question using only the context below.
If the answer isn't in the context, reply:
"I don't have enough information in the documents to answer this."

Context:
{context}

Question: {question}

Answer:"""


def load_rag_chain():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Set it in your environment or .env file.")

    print("Loading vector store...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )
    vectorstore = FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )

    llm = ChatGroq(
        model_name=DEFAULT_MODEL,
        temperature=0,
        max_tokens=2048,
        groq_api_key=api_key,
    )

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
    print(f"RAG chain ready ({DEFAULT_MODEL}).")
    return qa_chain


def ask(chain, question: str):
    result = chain.invoke({"query": question})
    return result["result"], result["source_documents"]


if __name__ == "__main__":
    chain = load_rag_chain()
    test_q = "What is this document about?"
    answer, sources = ask(chain, test_q)
    print(f"\nQ: {test_q}")
    print(f"A: {answer}")
    print(f"\nSources used: {len(sources)}")
    for i, doc in enumerate(sources, 1):
        print(f"  [{i}] {doc.page_content[:100]}...")
