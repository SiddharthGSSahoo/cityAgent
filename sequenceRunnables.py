from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough


Model=ChatMistralAI(model_name="mistral-small-2506")
Parser=StrOutputParser()

promptShort=ChatPromptTemplate.from_messages([
    ("system","You are a Qualified Being in Anyfield. Explain any Topic in Short and Concised Form"),
    ("human","Explain me this {Topic}")
])
promptDetail=ChatPromptTemplate.from_messages([
    ("system","You are a Qualified Being in Anyfield. Explain any Topic in Detailed and Simple Terms"),
    ("human","Explain me this {Topic}")    
])

# Repeatitive Work...
"""

print("Welcome to Topic Explainer AI...")
print("Enter 0 in Both to Exit.")
while True:
    Short=input("Enter Topic for Short Explanation:")
    Detailed=input("Enter Topic for Detailed Explanation:")
    if Short=="0" and Detailed=="0":
        break
    
    if Short!="0":
        final=promptShort.format(Topic=Short)
        print("Answer:\n",Parser.invoke(Model.invoke(final))) # or Model.invoke(final).content
    if Detailed!="0":
        final=promptDetail.format(Topic=Detailed)
        print("Answer:\n",Parser.invoke(Model.invoke(final)))

print("GoodBye...")

"""

# Parallel Work...(Using Runnables)
"""

Pipeline=RunnableParallel({
    "Short":RunnableLambda(lambda x: x["Short"])|promptShort|Model|Parser, # type: ignore
    "Detail":RunnableLambda(lambda x: x["Detail"])|promptDetail|Model|Parser # type: ignore
})


print("Welcome to Topic Explainer AI...")
print("Enter 0 in Both to Exit.")
while True:
    Short=input("Enter Topic for Short Explanation:")
    Detailed=input("Enter Topic for Detailed Explanation:")
    if Short=="0" and Detailed=="0":
        break
    print("Answer:\n",Pipeline.invoke({"Short":Short,"Detail":Detailed})) 
    # Returns Dictionary not Object...

"""

# Passthrough Work...(Using Runnables) (This is Used to Save Inbetween Outputs, Here: Code)
"""

Prompt=ChatPromptTemplate.from_messages([
    ("system","You are a code generator"),
    ("human","{topic}")
])

explainerPrompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant who explains code in simple terms"),
    ("human", "Explain the following code in simple words:\n{code}")
])

seq=Prompt|Model|Parser 
seq2=RunnableParallel({
    "code":RunnablePassthrough(),
    "explanation":explainerPrompt|Model|Parser
})

chain=seq|seq2
Result=chain.invoke({"topic":"Please write a code of Palindrome in Python "})
print(Result['code'])
print(Result['explanation'])

"""