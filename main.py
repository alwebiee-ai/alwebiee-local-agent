from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(
    model="llama3.2:1b"
)

template = '''
You are a friendly and knowledgeable assistant.
You are an expert in answering questions.
You will be given a question and you should provide a concise answer.
You should provide a one-line human conversational answer to the question.
Answer like a human would answer in a conversation.
If you don't know the answer, say "I don't know".
Here is the context you should use to answer the question:\n
{context} \n
Here is the question to answer: {question}
'''

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

while True:
    print("\n" + "-" * 30)
    question = input("Enter your question (or type 'q' to quit): ")
    print("-" * 30)    
    if question.lower() == 'q':
        break
    retrieved_docs = retriever.invoke(question)
    result = chain.invoke({"question": question, "context": retrieved_docs})
    print("Local Agent:", result)
    
