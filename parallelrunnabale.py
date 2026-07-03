from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda #created because our dictionary is not a runnable so we imported this
 

#component
model = ChatMistralAI(model = "mistral-large-latest")
parser = StrOutputParser()

#two different prompts
short_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in breif"
)

detailed_prompt = ChatPromptTemplate.from_template(
    "Explain the {topic} in detail"
)

chain = RunnableParallel({      #saved both the runnables in a dict as a key value pair and converted our dict into a runnable
    #lambda is Python syntax for creating a small anonymous function (a function without a name).
    "short" : RunnableLambda(lambda x : x["short"]) | short_prompt | model | parser,  #when the result dict comes then namelesss function that we made with lambda and variable x that we passed in it we assigned x as x["short"] means when the dict comes so extract values stored in short
    "detailed" : RunnableLambda(lambda x : x["detailed"]) | detailed_prompt | model | parser #when the result dict comes then namelesss function that we made with lambda and variable x that we passed in it we assigned x as x["detailed"] when the dict comes so extract values stored in detailed
})

#the below dict will go as a whole in above chain and there it will be seen by runnable lambda
result = chain.invoke({   #when we want to give different topics to both short and detailed prompt
    "short" : {"topic" : "Machine Learniing"},
    "detailed" : {"topic" : "Deep Learning"}
})

#used [ ] because in result the answer is stored in key value pair so we want to access the keys andd print there values and dict keys are acceessed by [ ]
print(result["short"])
print(result["detailed"])
