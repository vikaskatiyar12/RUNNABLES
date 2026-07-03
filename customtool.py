from langchain.tools import tool

@tool   #this is a decorator by writing @tool we created a tool of the below function
def get_greeting(name) -> str:    #created a function named get_greeting and this function is expected to return a string (str)
    """Generate a greeting message for the user"""  #this is called a docstring made this so when we connect llm to our tool llm knows what this tool does
    return f"Hello {name}, welcome to the AI world"

#these tools also  come into runnable so we can directly invoke the function that has now become a tool

result  = get_greeting.invoke({"name" : "Vikas"})
print(result)