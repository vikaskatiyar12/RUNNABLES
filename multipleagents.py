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

tools = {
    "get_weather" : get_weather,
    "city_news" : city_news
}

llm_with_tools = llm.bind_tools([get_weather , city_news]) #we tell llm here are the tools you are allowed to use. if the user's question matches one of them, you can request that tool

#agent loop - very very important

messeages = [] #to make the chat bot remember history and store all the AI,system,human messages

print("Travel maxing")
print("Type exit to quit the chat")

while True:
    user_input = input("You : ")
    if user_input.lower() == "exit":
        break
    messeages.append(HumanMessage(user_input))

    while True:
        result = llm_with_tools.invoke(messeages)

        messeages.append(result)

                #if tool is required
        if result.tool_calls:
            for tool_call in result.tool_calls:
                tool_name = tool_call["name"]

                #human in the loop
                confirm = input(f"Agent wants to call {tool_name} Approve y/n")

                if confirm.lower() == "no":
                    print("Tool call denied cant get the information")
                    break

                #execute tool
                tool_result = tools[tool_name].invoke(tool_call)

                print(tool_result.content)

                messeages.append(ToolMessage(  #Add the tool's result to the conversation history so the LLM can see it if we didnt do this then we have got the weather but llm didnt have known the result
                    content=tool_result,
                    tool_call_id=tool_call["id"]
                ))

            continue

        else:
            print(result.content)
            break


#what is happening in above code is

#user input -> tool executes -> ToolMessage added -> LOOP AGAIN -> LLM(final answer)