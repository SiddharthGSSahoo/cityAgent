from dotenv import load_dotenv
load_dotenv()

import os
import json
import requests
from rich import print
from tavily import TavilyClient
from langchain.tools import tool
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableParallel,RunnableLambda, RunnableWithMessageHistory

from langchain.agents import create_agent 
from langchain.agents.middleware import wrap_tool_call



@tool # Weather Tool...
def getWeather(City: str) -> str:
    """Get Current Weather of a City"""
    API_KEY=os.getenv("OPENWEATHER_API_KEY")
    URL=f"http://api.openweathermap.org/data/2.5/weather?q={City},IN&appid={API_KEY}&units=metric"
    

    Response=requests.get(URL)
    Data=Response.json()
    if str(Data.get("cod"))!="200":
        return f"Error: {Data.get('message', 'Could not fetch weather')}"
    

    Temp=Data["main"]["temp"]
    Desc=Data["weather"][0]["description"]
    return f"Weather in {City}: {Desc},{Temp}°C"

@tool # News Tool...
def getNews(City: str,saveNews: bool=False):
    """Get Latest News of a City"""
    try:
        # Fetch News...
        tClient=TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        clientResponse=tClient.search(
                query=f"Latest news about the {City}",
                topic="news",    
                search_depth="basic",
                max_results=3
            )
        if not clientResponse.get("results"):
                return f"No news found for {City}."
        
        # Curate News...
        News=[]
        for Article in clientResponse.get("results",[]):
            ArticleInfo={
                "Title": Article.get("title", ""),
                "Content": Article.get("content", ""),
                "URL": Article.get("url", "")
            }
            News.append(ArticleInfo)
        finalOutput={
            "City":City,
            "newsCount":len(News),
            "News": News
        }  

        # Save and Return News...
        if saveNews:
            with open(f"{City.capitalize()}_NEWS.json","w",encoding="utf-8") as f:
                json.dump(finalOutput,f,indent=4,ensure_ascii=False)
                print(f"News for {City.capitalize()} Saved as {City.capitalize()}_NEWS.json...")
        return json.dumps(finalOutput,indent=4)

    except Exception as e:
        return f"Error: {e}" 



Prompt=ChatPromptTemplate.from_template(
    """
    You are a City Agent.
    Answer the Query as Best as you can.
    
    City: {City}
    Query: {query}
    """
)
Parser=StrOutputParser()
Model=ChatMistralAI(model_name="mistral-small-2506")
Tools={
    "getWeather": getWeather,
    "getNews": getNews
}
toolsModel=Model.bind_tools([getWeather,getNews])

# Without Runnables...(with HUMAN IN LOOP)
"""

print("Welcome to Agent AI...(*Enter 0 to Exit*)")
print("Get your City related Information in Seconds...")
while True:
    City=input("Enter City:")
    Query=input("Query to be Searched:")
    if Query=="0":
        break
    Messages: list[BaseMessage]=[] # Message History...
    finalPrompt=Prompt.format(City=City,query=Query)
    Messages.append(HumanMessage(content=finalPrompt))
    Response=toolsModel.invoke(finalPrompt)
    Messages.append(Response)
    if Response.tool_calls:
        for i,toolName in enumerate(Response.tool_calls):
            toolName=Response.tool_calls[i]["name"]
            
            # HUMAN IN LOOP: 
            Decision=input(f"The Agent wants to use the Tool {toolName}. Do you want to use it? (y/n)")
            if Decision.lower()!="y":
                Messages.append(ToolMessage(content=f"User Denied Tool({toolName}) Usage..."))
                continue

            toolResponse=Tools[toolName].invoke(Response.tool_calls[i])
            Messages.append(toolResponse)

    finalResponse=Model.invoke(Messages)
    print(finalResponse)

    print("___]Route Followed[___")
    print(Messages)

"""


# Using Runnables...(Not Working Properly)
"""

initiateToolsModel=RunnableParallel({
    "orgPrompt": Prompt,
    "aiResponse": Prompt|toolsModel
})

def callTools(Response):
    Messages: list[BaseMessage]=[]
    Messages.append(HumanMessage(content=Response["orgPrompt"].to_messages()))
    Messages.append(Response["aiResponse"])
    for i,toolName in enumerate(Response["aiResponse"].tool_calls):
        toolName=Response["aiResponse"].tool_calls[i]["name"]
        toolResponse=Tools[toolName].invoke(Response["aiResponse"].tool_calls[i])
        Messages.append(toolResponse)
    
    return Messages 
    
print("Welcome to Agent AI...(*Enter 0 to Exit*)")
print("Get your City related Information in Seconds...")
while True:
    City=input("Enter City:")
    Query=input("Query to be Searched:")
    if Query=="0":
        break
    agentPipelineResponse=(
        initiateToolsModel
        |RunnableLambda(callTools)
        |Model
        |Parser
    )
    finalOutput=agentPipelineResponse.invoke({"City":City,"query":Query})
    print(finalOutput)
    
"""

# Using create_agent() and wrap_tool_call() for Middleware for HUMAN IN LOOP...

Model=ChatMistralAI(model_name="mistral-small-2506")
@wrap_tool_call
def humanApproval(request,handler):
    """Ask for human approval before every tool call."""
    toolName=request.tool_call["name"]
    confirm=input(f"Agent wants to call '{toolName}'. Approve? (yes/no): ")

    if confirm.lower()!="yes":
        return ToolMessage(
            content="Tool call denied by user.",
            tool_call_id=request.tool_call["id"]
        )

    return handler(request)  

agent=create_agent(
    Model,
    tools=[getWeather,getNews],
    system_prompt="You are a helpful city assistant.",
    middleware=[humanApproval]
)

print("City Agent | type exit to quit")

while True:
    Query=input("You: ")
    if Query.lower()=="exit":
        break 
    result=agent.invoke({
        "messages": [{"role": "user", "content": Query}]
    })
    print("Bot: ", result['messages'][-1].content )