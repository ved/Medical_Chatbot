import os
from src.helper import load_pdf, text_split, download_hugging_face_embeddings
from langchain import embeddings
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()
PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')


# 1. Initialize the Pinecone Client (Modern v3+ way)
pc = Pinecone(api_key=PINECONE_API_KEY) 

index_name = "medicine-index"

print(
    f"Checking if index '{index_name}' exists in Pinecone..."
)


#Start usage of HELPER
extracted_data = load_pdf("Data/")
text_chunks = text_split(extracted_data)
embeddings = download_hugging_face_embeddings()
#End usage of HELPER

# 2. Use the dedicated LangChain-Pinecone class to STORE your chunks
docsearch = PineconeVectorStore.from_texts(
    [t.page_content for t in text_chunks], 
    embeddings, 
    index_name=index_name
)


