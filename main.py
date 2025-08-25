import streamlit as st
from query_database import load_database, get_combined_context, query_llm, retrieve_documents

st.title("LangChain RAG: News Research Tool")
st.write("Welcome to the LangChain RAG Research Tool Streamlit app!")

st.sidebar.title("News article links:")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}:")
    urls.append(url)

button_clicked = st.sidebar.button("Fetch Articles")

if button_clicked:
    st.sidebar.success("Articles fetched and processed!")

user_query = st.text_input("Enter your research query:")

vectorstore = load_database()
if user_query:
    st.write(f"Searching for: {user_query}")
    # Placeholder for future RAG logic
    docs, sources = retrieve_documents(vectorstore, user_query)
    combined_context = get_combined_context(docs)
    #print("Combined Context:\n", combined_context)

    response = query_llm(user_query, combined_context)
    st.info(f"{response.content} \n\nSources: {sources}")