from typing import List
from get_embedding_function import get_embedding_function
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain_openai.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

DB_PATH = "db/faiss_index"
PROMPT = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def load_database():
    enbeddings = get_embedding_function()
    vectorstore = FAISS.load_local(DB_PATH, enbeddings, allow_dangerous_deserialization=True)
    return vectorstore

def retrieve_documents(vectorstore: FAISS, query: str) -> List[Document]:
    docs = vectorstore.similarity_search(query, k=3)
    sources = [doc.metadata.get("source", "Unknown") for doc in docs]
    return docs, sources

def get_combined_context(docs: List[Document]) -> str:
    combined_text = "\n\n----\n\n".join([doc.page_content for doc in docs])
    return combined_text

def query_llm(user_query: str, context: str) -> str:
    model = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.2)
    prompt_template = ChatPromptTemplate.from_template(PROMPT)
    formatted_prompt = prompt_template.invoke({"question": user_query, "context": context})
    response = model.invoke(formatted_prompt)
    #print("Full LLM Response:", response)
    return response


if __name__ == "__main__":
    user_query = input("Enter your query: ")
    vectorstore = load_database()
    docs = retrieve_documents(vectorstore, user_query)
    combined_context = get_combined_context(docs)
    #print("Combined Context:\n", combined_context)

    response = query_llm(user_query, combined_context)
    print("Question:", user_query)
    print(f"response: {response.content}")
