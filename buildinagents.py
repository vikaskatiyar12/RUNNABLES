from dotenv import load_dotenv
load_dotenv()
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

search_tools = TavilySearchResults(max_results = 5) #only give 5 max results

llm = ChatMistralAI(model = "mistral-large-latest")

parser = StrOutputParser()
 
prompt = ChatPromptTemplate.from_messages([   #we use from_template when we dont want to give to many roles to the model and if we do then use .from_messages
    """
 ("system" : you are a helful assistant
carefully summarize the news into clear bullet points),
 ("human" : {news})
"""
])

chain = prompt | llm | parser

news_result = search_tools.run("Latest war news of 2026")  #used tavily for this because mistral does not have that much data right now

result = chain.invoke({"news" : news_result})

print(result)