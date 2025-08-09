# from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


# embed_model = OllamaEmbedding(
#     model_name="nomic-embed-text:latest",
#     base_url="http://localhost:11434",
#     ollama_additional_kwargs={"mirostat": 0},
# )

embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-base-en-v1.5")


llm = Ollama(model="deepseek-r1:1.5b", request_timeout=120.0)
