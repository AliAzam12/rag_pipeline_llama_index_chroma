from models import llm, embed_model
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex,Settings
from config import COLLECTION_NAME,CHROMA_DB_DIR

Settings.llm = llm
Settings.embed_model = embed_model
db2 = chromadb.PersistentClient(path=CHROMA_DB_DIR)
chroma_collection = db2.get_or_create_collection(COLLECTION_NAME)
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
index = VectorStoreIndex.from_vector_store(
    vector_store,
    embed_model=embed_model,
)

# Query the index
query_engine = index.as_query_engine(response_mode="compact")  # Or "verbose" to include all info
response = query_engine.query("Who is abrar ahmed")

# Print final answer
print("Answer:\n", response)

# Print retrieved context
print("\n--- Retrieved Context ---")
for i, node in enumerate(response.source_nodes):
    print(f"\n[Context #{i+1}]")
    print(node.node.get_content())
    