from langchain_openai.embeddings import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

def get_embedding_function():
    llm = OpenAIEmbeddings(model="text-embedding-3-small")
    return llm



