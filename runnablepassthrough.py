from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser  #using this we will get the structured output or else we would ge many other things with output
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda


#1. prompt template
code_prompt = ChatPromptTemplate.from_messages([           #code got generated over here
    ("system", "you are a code generator"),
    ("human", "{topic}")
])

explain_prompt = ChatPromptTemplate.from_messages([         #this gave the message to the ai to explain the code
    ("system", "you are a helpfyl ai that explains code in a simple way"),
    ("human", "Explain the following code in simple words: \n{code}")
])

#2. model
llm = ChatMistralAI(model = "mistral-large-latest")

#3. Output Parser
parser = StrOutputParser()


seq = code_prompt | llm | parser    #from this chain we got the code made by llm


seq2 = RunnableParallel(
    {"code" : RunnablePassthrough(),        #that same code got passed here but beacuse of passthrough the code  came as it is in output
    "explanation" : explain_prompt | llm | parser      #that code got explained here in simple words
})


chain = seq | seq2   #in this chain seq give the code and that code passes through seq2 and seq2 gives the code as it is and also the explanation


result = seq.invoke({"topic" : "write a code for palindrome"}) #we will just send the topic inside this the topic that is required iin prompt above
print(result["code"])   #we specifically wanted to print code
print(result["explanation"])   #we specifically wanted to print explanation
