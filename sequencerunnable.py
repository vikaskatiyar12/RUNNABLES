from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser  #using this we will get the structured output or else we would ge many other things with output

#1. prompt template
prompt = ChatPromptTemplate.from_template(
    "Explain the {topic} nicely and easily"
)

#2. model
llm = ChatMistralAI(model = "mistral-large-latest")

#3. Output Parser
parser = StrOutputParser()

#what we did below is called a runnable sequence because everything is in sequence in chain

#earlier we use to do all of this but now we can just make the chain although chains do not exist now but we will make a variable chains and invoke that so that becomes a runnable
chain = prompt | llm | parser
result = chain.invoke("Machine Learning") #we will just send the topic inside this the topic that is required iin prompt above
print(result)

