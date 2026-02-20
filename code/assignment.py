import json
import ollama
from ollama import Client
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
import os
from chromadb.utils import embedding_functions


chat_bot = ollama.Client(host="http://localhost:11434")
# 1. Initialize the local Vector Database (ChromaDB)
client = chromadb.PersistentClient()
remote_client = Client(host=f'http://localhost:11434')
ollama_ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text", url="http://localhost:11434/api/embeddings"
)

counter=0
if os.path.exists("counter.txt"):
    with open("counter.txt", "r") as f:
        counter = int(f.read())
        
collection = client.get_or_create_collection(
    name="simple_tryout",
    embedding_function=ollama_ef,
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=0,
    separators=['.','\n']
)

with open('articles.json', 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i < counter:
            print(f"skipping line {i}")
            continue

        print(f"adding line {i}")
        article = json.loads(line)
        content = article["content"]
        chunks = [c.strip() for c in splitter.split_text(content) if c.strip()]
        
        if not content:
            continue
        
        for j, chunk in enumerate(chunks):
            collection.add(
                ids=[f"article_{i}_chunk_{j}"],
                #embeddings=[embedding],
                documents=[chunk],
                metadatas=[{"title": article["title"]}]
            )
        counter+=1
        

print("Database built successfully!")

with open("counter.txt", "w") as f:
    f.write(str(counter))

while True:
    usr_input = input("how may i help you? ")
    
    results = collection.query(query_texts=[usr_input], n_results=2)
    retrieved_docs = results['documents'][0]
    context = "\n\n".join(retrieved_docs)


    prompt = f"""You are a helpful assistant. Answer the question based on the context provided. Use the information in the context to form your answer. If context does not have enough information just say "I don't know"

    Context: {context}

    Question: {usr_input}

    Answer:"""

    response = chat_bot.generate(
        model="qwen2.5:3b", 
        prompt=prompt,
        options={
            "temperature": 0.1
        }
    )

    answer = response['response']

    print(answer)

    user_continue = input("do you want to continue? (y/n): ")
    if user_continue.lower() != 'y':
        break 