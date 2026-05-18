from email import message
from multiprocessing import context

from flask import Flask, render_template, jsonify, request
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.helper import get_clean_rolling_history, load_pdf, text_split, download_hugging_face_embeddings
from src.prompt import prompt_template
from src.store_index import docsearch, index_name,embeddings
#from langchain import embeddings
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
from langchain_ollama import ChatOllama,OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import MessagesPlaceholder
import os

app = Flask(__name__)

load_dotenv()

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')

# Load the existing index using the modern partner package
docsearch = PineconeVectorStore.from_existing_index(
   index_name=index_name, 
   embedding=embeddings
)

# Initialize the 14B model
llm = ChatOllama(
    model="qwen2.5-coder:14b",
    temperature=0.3, # Lower temperature is better for medical accuracy
    num_ctx=4096     # Adjust based on your GPU memory
)

# --- STEP A: CONTEXTUALIZE THE QUESTION ---
# This prompt tells the LLM to rewrite vague follow-up questions using the chat history
contextualize_q_system_prompt = """CRITICAL RULE: Look at the conversation history starting from the most recent message and move backward. \
    Find the very first specific medical condition mentioned (e.g., "Allergic Rhinitis"). Rewrite the user's question to explicitly include that specific \
    condition and nothing else.
    Example: If the user asks "what are the symptoms?" and the closest disease mentioned in the logs is "allergic rhinitis", you MUST rewrite it to: \
    "What are the symptoms of allergic rhinitis?". Do not guess other conditions."""

contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder(variable_name="chat_history"), # Tracks conversation
        ("human", "{input}")
    ]
)

# Create a retriever that automatically rewrites questions based on history
history_aware_retriever = create_history_aware_retriever(
    llm, docsearch.as_retriever(search_kwargs={'k': 2}), contextualize_q_prompt
)


# --- STEP B: THE STANDARD QA CHAIN ---
# We update your prompt to include a MessagesPlaceholder for the history
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", prompt_template),
        MessagesPlaceholder(variable_name="chat_history"), # Keep history in the final prompt too
        (
            "human", 
            """Context: {context}
            
            Instructions: Answer the question below using only the Context provided above. If the Context is empty, blank, or completely unrelated to the question, you MUST reply with exactly: "I don't know." Do not use external knowledge.
            
            Question: {input}
            Helpful Answer:"""
        ),
    ]
)

question_answer_chain = create_stuff_documents_chain(llm, prompt)


# --- STEP C: THE FINAL CONVERSATIONAL RAG CHAIN ---
# We plug the new history_aware_retriever here instead of the raw retriever
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

@app.route("/")
def index():
    return render_template("chat.html")

chat_history = []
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
    
    input = message.strip()
    global chat_history  # Ensure we modify the global history list
        
    try:
        # 3. Securely invoke your RAG chain
        print("\n========== MEMORY CHECK ==========")
        print("User just typed:", input)
        print("Current contents of chat_history array:", chat_history)
        print("==================================\n")

        recent_history = chat_history[-4:] if len(chat_history) > 4 else chat_history
        
        # 1. Get the clean, sliced memory snapshot
        optimized_history = get_clean_rolling_history(chat_history, max_turns=2)
        print("--- DEBUG: History Sent to Retriever ---")
        print("Current contents of Optimized history:", optimized_history)
        print("----------------------------------------")
        response = rag_chain.invoke({"input": input,"chat_history": optimized_history})
        answer = str(response["answer"])
        print("Model response:", answer)

        # CRITICAL: Append the current turn to the chat history so it remembers next time
        chat_history.append(("human", input))
        chat_history.append(("assistant", answer))
        return str(answer)
        
    except Exception as e:
        print(f"Error during RAG invocation: {e}")
        return "An internal processing error occurred. Please try again."

if __name__ == "__main__":   
    app.run(host="0.0.0.0",port=8081, debug=True)

