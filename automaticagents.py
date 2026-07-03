#loading all the libraries
from dotenv import load_dotenv
load_dotenv()

import os #os is used to interact with the operating system, such as reading environment variables, working with files, and managing directories.
import requests #The requests library is used to send HTTP requests to websites or APIs.

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from rich import print
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call #this will help us create a middleware tool call 

#lets create some tools 

#1 weather tool
@tool
def get_weather(city : str) -> str:
    """ Get the weather of the current city"""
    API_KEY = os.getenv("OPENWEATHER_API_KEY")
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
    response = requests.get(url)  #Go to this URL on the internet and ask the weather server for information.
    data = response.json() #The weather server sends data in JSON format -> .json() converts this JSON into a Python dictionary -> Now data is simply a dictionary.

    #print("DEBUG : ", data) #This prints the entire dictionary, we print this only to see what the API returned the api will return many things like temp,weather,description,cod
    if data.get("cod") != 200:  #if everything iss good  we get cod = 200 or else cod = 404
        return f"Error: {data.get("message" , "could  not fetch weather")}"  
#we cannot guarantee that every error response from the API will include a "message" field. instead of your program crashing or returning None, it will always have something meaningful to return
    
    temp = data["main"]["temp"] #we get very big response so  we want to store data -> main -> temp then store temp in temp variable
    desc = data ["weather"][0]["description"] #same happens here data -> weather(weather was a list it had multiple things so we wrote 0 to get first o/p) -> description

    return f"Weather in {city} : {desc},{temp}C"


#2 tavily news tool

API_KEY = os.getenv("TAVILY_API_KEY")
tavily_client = TavilyClient(api_key=API_KEY)


@tool
def city_news(city : str) -> str:
    """ Get me the latest travel relevant news for the city"""
    response = tavily_client.search(    #this asks Tavily to search the internet.
        query = f"latest news in {city}", #city name that iss input will take the place of the {city}
        search_depth = "basic", #do the basic searching for the entered city name
        max_results = 3 #only return 3 most important results
    )

    result = response.get("results",[]) #Take the value stored in "results" that we got fron taliv and store it in result as a list

    if not result:  #if the list is empty
        return f"No news found for {city}" 
    
    news_list = [] #if the list is not empty we come to this part of the code and a new list is created

    for r in result:  #we returned 3 articles of news and go to each 1 at a time
        title = r.get("title", "No title") #Try to get the value of the "title" key. If it doesn't exist, use "No title" instead.
        url = r.get("url", "") #if the article had a url then return that url else keep the url empty we can write no url available in that empty ""
        snippet = r.get("content", "") #if the article has a content then return that else keep the space empty we can write no context availabe in that ""
        
        news_list.append(
            f"- {title}\n {url}\n {snippet[:200]}....."
        )
    
    return f"Latest news in {city}: \n\n" + "\n\n".join(news_list)
#Take every item in the list and combine them into one long string. Put "\n\n" between every item from news_list[] list

llm = ChatMistralAI(model = "mistral-large-latest")


agent = create_agent(  ##The agent automatically creates a ToolMessage if a tool is needed.
    llm,
    tools = [get_weather , city_news], 
    system_prompt = "you are a helpful travel agent "  #here is our system message
)

print("Travel maxxing   |   Type exit to quit")

while True:
    user_input = input("You : ")
    if user_input.lower() == "exit":
        break
    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]}) #here we made a conversation history and told that its from a user and the content is also above given (user message)
    
    print("Bot : ", result["messages"][-1].content) #we will get humman message, multiple tool and AI message so we want the last AI message because that will have the answers for the question
    # -1 will give us the last element in the list and last element is last AI message