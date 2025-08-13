import streamlit as st
from langchain_community.llms import Ollama

st.title("KIBuddy AI 💰 (Ollama)")


model = st.selectbox("🧠 Выбери модель", ["llama3", "gemma", "mistral"])

# Создаём LLM через Ollama
llm = Ollama(model=model)

prompt = st.text_input("💬 Задай вопрос по финансам:")

if prompt:
    response = llm.invoke(prompt)  # Запрос в локальный Ollama
    st.subheader("📊 Ответ:")
    st.write(response)
else:
    st.info("Введите вопрос, чтобы начать.")

import requests

def ask_ollama(prompt, model="llama3"):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,

        "prompt": prompt
    }
    response = requests.post(url, json=payload, stream=True)
    answer = ""

    for line in response.iter_lines():
        if line:
            decoded_line = line.decode('utf-8')
            # Обычно модель отсылает частями, собираем в один ответ
            answer += decoded_line

    return answer

if __name__ == "__main__":
    user_prompt = input("Введите вопрос для Ollama: ")
    reply = ask_ollama(user_prompt)
    print("Ответ модели:", reply)

from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import Ollama

# 1. Загружаем документы
loader = TextLoader('finance_materials.txt')  # твой файл с материалами
documents = loader.load()

# 2. Разбиваем на куски для индекса
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = text_splitter.split_documents(documents)

# 3. Создаем эмбеддинги (локальные, чтоб не в облако)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 4. Создаем векторную базу
vectorstore = FAISS.from_documents(texts, embeddings)

# 5. Создаем цепочку для вопрос-ответ
retriever = vectorstore.as_retriever()
llm = Ollama(model="llama3")

qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# 6. Задаем вопрос и получаем ответ
query = "Как правильно распределить семейный бюджет?"
answer = qa.run(query)
print(answer)

