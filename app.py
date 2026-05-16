from flask import Flask, render_template, jsonify, request
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.helper import load_pdf, text_split, download_hugging_face_embeddings
from langchain import embeddings
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
import os

app = Flask(__name__)

load_dotenv()

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')

embeddings = download_hugging_face_embeddings()

index_name = "medicine-index"
# Load the existing index using the modern partner package
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name, 
    embedding=embeddings
)
query = "What are Allergies"

# Perform the search
docs = docsearch.similarity_search(query, k=3)


# Initialize the 14B model
llm = ChatOllama(
    model="qwen2.5-coder:14b",
    temperature=0.3, # Lower temperature is better for medical accuracy
    num_ctx=4096     # Adjust based on your GPU memory
)

#
# 1. Define your system prompt
system_prompt = (
    "Use the given context to answer the question. "
    "If you don't know the answer, say you don't know. "
    "Context: {context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

# 2. Create the 'Stuff' chain (combines docs into the prompt)
question_answer_chain = create_stuff_documents_chain(llm, prompt)
#chain_type_kwargs={"prompt": PROMPT}


# 3. Create the final Retrieval Chain
rag_chain = create_retrieval_chain(docsearch.as_retriever(search_kwargs={'k': 2}), question_answer_chain)



@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["GET", "POST"]) # Ensure both methods are supported
def chat():
    # 1. Look for the message safely across GET, POST (Form), or POST (JSON)
    message = (
        request.args.get("msg") or 
        request.form.get("msg") or 
        (request.json.get("msg") if request.is_json else None)
    )
    
    # 2. Safety Gate: Guard against blank or None values
    if not message or message.strip() == "":
        print("Warning: Received an empty or None input from front-end.")
        return "Please type a valid medical question."
        
    input_text = message.strip()
    print("User input:", input_text)
    
    try:
        # 3. Securely invoke your RAG chain
        response = rag_chain.invoke({"input": input_text})
        print("Model response:", response["answer"])
        return str(response["answer"])
        
    except Exception as e:
        print(f"Error during RAG invocation: {e}")
        return "An internal processing error occurred. Please try again."

if __name__ == "__main__":   
    app.run(host="0.0.0.0",port=8081, debug=True)

