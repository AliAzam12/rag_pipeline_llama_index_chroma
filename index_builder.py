from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
import os
from config import PDF_DIR, COLLECTION_NAME, CHROMA_DB_DIR
from models import llm, embed_model

# Set global settings
Settings.llm = llm
Settings.embed_model = embed_model
# create the vector database and the index
db = chromadb.PersistentClient(path=CHROMA_DB_DIR)
documents = SimpleDirectoryReader(input_dir=PDF_DIR).load_data()
chroma_collection = db.get_or_create_collection(COLLECTION_NAME)
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(
    documents, 
    storage_context=storage_context,
    transformations=[SentenceSplitter(chunk_size=1024, chunk_overlap=100)]
    
)
 