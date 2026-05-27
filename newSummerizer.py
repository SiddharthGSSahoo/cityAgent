from dotenv import load_dotenv
load_dotenv()

from langchain_tavily import TavilySearch
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

searchTool=TavilySearch(max_results=5)
Model=ChatMistralAI(model_name="mistral-small-2506")
Parser=StrOutputParser()


"""
from_messages vs from_template...
Multiline string inside a list to from_messages([]). 
While LangChain will tolerate this and assume it's a Human Message, 
it is much cleaner and safer to use ChatPromptTemplate.from_template() 
When you are only using a single block of text.
"""
Prompt=ChatPromptTemplate.from_template(
    """
    You are a Heplful Assistent
    Summerize the News in Clean and Clear Bullet Points
    
    News: {News}
    """
)

# Without Runnables...
"""
Pipeline=Prompt|Model|Parser
News=searchTool.run("Latest AI News in 2026")
Result=Pipeline.invoke({"news":News})
"""

# With Runnables...
Pipeline=RunnableParallel({
    "Summary":searchTool|RunnableLambda(lambda searchResults: {"News":searchResults})|Prompt|Model|Parser
})

print("Welcome to Topic Explainer AI...")
print("Enter 0 in Both to Exit.")
while True:
    News=input("Enter the Topic/News to be Summarized:")
    if News=="0":
        break
    print("Answer:\n",Pipeline.invoke({"query":News})["Summary"]) # "query" is a Keyword for searchTool...