from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    prompt = PromptTemplate.from_template(
        "Write a short summary of {topic} in two sentences for a beginner. "
        "Then give exactly two interesting facts as a numbered list."
    )
    llm = ChatOllama(model="gemma4:12b", temperature=0, reasoning=False)
    chain = prompt | llm

    response = chain.invoke({"topic": "black holes"})
    print(response.content)
    print(response.response_metadata)


if __name__ == "__main__":
    main()
