from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


#Extract data from the PDF
def load_pdf(data):
    loader = DirectoryLoader(data,
                    glob="*.pdf",
                    loader_cls=PyPDFLoader)
    
    documents = loader.load()

    return documents

#Create text chunks
def text_split(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 800, chunk_overlap = 200)
    text_chunks = text_splitter.split_documents(extracted_data)
    print(f"Number of text chunks created: {len(text_chunks)}")
    return text_chunks


#download embedding model
def download_hugging_face_embeddings():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embeddings


def get_clean_rolling_history(history_list, max_turns=2):
    """
    1. Filters out any failed turns ("I don't know.") so they don't pollute the context.
    2. Slices the history to only look at the most recent successful interactions.
    """
    # Filter out pairs where the assistant said "I don't know."
    clean_history = []
    
    # Iterate through history in pairs (Human, Assistant)
    for i in range(0, len(history_list), 2):
        if i + 1 < len(history_list):
            human_turn = history_list[i]
            assistant_turn = history_list[i+1]
            
            # Skip this turn if the assistant failed to find data
            if "I don't know" in assistant_turn[1] or "cannot find information" in assistant_turn[1]:
                continue
            
            clean_history.append(human_turn)
            clean_history.append(assistant_turn)
            
    # Slice to only keep the last 'max_turns' (e.g., 2 turns = 4 items)
    entry_limit = max_turns * 2
    return clean_history[-entry_limit:]




