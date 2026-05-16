import os
from src.helper import load_pdf, text_split, download_hugging_face_embeddings
from langchain import embeddings
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()
PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
print(PINECONE_API_KEY)
 

# 1. Initialize the Pinecone Client (Modern v3+ way)
pc = Pinecone(api_key=PINECONE_API_KEY) 

index_name = "medicine-index"

extracted_data = load_pdf("Data/")
text_chunks = text_split(extracted_data)
embeddings = download_hugging_face_embeddings()

query_result = embeddings.embed_query("Hello world")


# 2. Use the dedicated LangChain-Pinecone class to store your chunks
docsearch = PineconeVectorStore.from_texts(
    [t.page_content for t in text_chunks], 
    embeddings, 
    index_name=index_name
)

# Load the existing index using the modern partner package
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name, 
    embedding=embeddings
)

query = "What are Allergies"

# Perform the search
docs = docsearch.similarity_search(query, k=3)

print("Result:", docs)

print("--- PROCESS COMPLETE ---")