from dotenv import load_dotenv  
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv() #env dosyasını oku

# Part 1: Test the Groq connection
client = Groq() #groq a bağlanma
print("Available models:")
for model_info in client.models.list().data: #groq model ekrana yaz
    print(" -", model_info.id)

# Part 2: Test the embedding model
embedder = SentenceTransformer("intfloat/multilingual-e5-base") #metni sayıya çeviren model
vector = embedder.encode("query: hello world") #hello world sayı listesi
print("Vector length:", len(vector))
print("First 5 numbers:", vector[:5])