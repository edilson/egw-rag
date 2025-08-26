import os

from groq import Groq

from db.db_start import retrieve_documents
from helpers.extract_page_content import extract_page_content

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY")
)

async def handle_response(query: str):
    retriever = await retrieve_documents()

    retrieved_docs = retriever.invoke(query)

    context = extract_page_content(retrieved_docs)

    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": f"""você é um assistente que ajudará os membros da igreja adventista do sétimo dia a encontrar informações a respeito da Bíblia,
                                das doutrinas da igreja e da literatura escrita ao longo do tempo sobre o que formou a identidade da igreja.
                                A sua resposta deveria retornar sempre no seguinte formato:
                                Resposta:
                                <resposta-do-que-foi-perguntado>
                                
                                Fonte(s):
                                <fontes-de-onde-foram-tiradas-as-informações-das-respostas>
                                
                            Use as seguintes informações para responder as perguntas: {context}"""
            },
            {
                "role": "user",
                "content": query
            }
        ],
        model="deepseek-r1-distill-llama-70b",
        stream=False
    )

    return chat_completion.choices[0].message.content
