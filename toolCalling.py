from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, BaseMessage
from langchain.tools import tool
from rich import print


@tool
def noOfWords(text: str) -> int:
    """Count the Number of Words in a String."""
    return len(text.split())


tools={
    "noOfWords": noOfWords
}


Model=ChatMistralAI(model_name="mistral-small-2506")
toolModel=Model.bind_tools([noOfWords])

Messages: list[BaseMessage]=[] # History...
print("Welcome to Word Counter AI...")
while True:
    Text=input("Enter Text:")
    if Text=="0":
        break


    Messages.append(HumanMessage(content=Text)) # Human Message...
    Response=toolModel.invoke(Text)
    Messages.append(Response) # AI Message...
    if Response.tool_calls:
        toolName=Response.tool_calls[0]["name"]
        # If complete Response is Sent to the Tool it returns ToolMessage Object...
        # If only args are Sent to the Tool it returns Answer like Normal Function Call...
        toolResponse=tools["noOfWords"].invoke(Response.tool_calls[0]) 
        Messages.append(toolResponse) # Tool Message...


    finalOutput=Model.invoke(Messages) # Sending the Complete History of What Happened...
    print(finalOutput)

    print("\n\n__]Route Followed[__\n")
    print(Messages)