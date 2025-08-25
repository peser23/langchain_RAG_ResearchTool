from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.url import UnstructuredURLLoader
from get_embedding_function import get_embedding_function
import os

URL1 = "https://www.investopedia.com/tesla-leads-mega-cap-tech-stock-rally-after-powell-points-to-possible-rate-cut-11796252"
URL2 = "https://www.investopedia.com/articles/markets/052316/tesla-stock-capital-structure-analysis-tsla.asp"
URL3 = "https://digitaldefynd.com/IQ/tesla-financial-strategy/"

DB_PATH = "db/faiss_index"

def clear_database():
    if os.path.exists(DB_PATH):
        for file in os.listdir(DB_PATH):
            file_path = os.path.join(DB_PATH, file)
            if os.path.isfile(file_path):
                os.remove(file_path)
        os.rmdir(DB_PATH)
        print(f"Cleared existing database at {DB_PATH}")
    else:
        print(f"No existing database found at {DB_PATH}")

def main():
    # Load documents from URLs
    loader = UnstructuredURLLoader(urls=[URL1, URL2, URL3])
    documents = loader.load()
    print(f"Loaded {len(documents)} documents from URLs.")


    #Split documents into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")

    # Create embeddings
    embeddings = get_embedding_function()

    # Create a FAISS vector store from the texts and embeddings
    clear_database()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Save the vector store to disk
    vectorstore.save_local(DB_PATH)

if __name__ == "__main__":
    main()

