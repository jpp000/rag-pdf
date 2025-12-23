from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_classic.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from pprint import pprint

load_dotenv()

prompt_template = """
Responda a pergunta do usuário abaixo:
{question}

Com base nos dados abaixo:
{context}
"""

def main():
    user_question = input("Digite sua pergunta: ")

    embedding_function = OllamaEmbeddings(model="nomic-embed-text")
    db = FAISS.load_local("faiss_index", embedding_function, allow_dangerous_deserialization=True)

    results = db.similarity_search_with_relevance_scores(query=user_question, k=5)

    if len(results) == 0:
        print("Desculpe, não encontrei informações relevantes.")
        return

    best_similarity = results[0][1]
    print(f"Score de similaridade do melhor match: {best_similarity:.2%}")
    
    if best_similarity < 0.5:
        print(f"Desculpe, não encontrei informações relevantes (similaridade: {best_similarity:.2%}).")
        return

    context = "\n\n".join([doc.page_content for doc, _ in results])

    prompt = ChatPromptTemplate.from_template(prompt_template)
    prompt = prompt.invoke({"question": user_question, "context": context})

    model = ChatOllama(model="llama3.2:1b")
    response = model.invoke(prompt)

    print("Resposta:", response.content)

main()
