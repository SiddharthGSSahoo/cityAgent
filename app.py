import streamlit as st
import os
import json
import requests
from dotenv import load_dotenv
from tavily import TavilyClient

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, BaseMessage, ToolMessage, AIMessage
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
from langchain.tools import tool

# Load environment variables
load_dotenv()

# Set up page configurations
st.set_page_config(
    page_title="LangChain Runnables & Agents Dashboard",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Sleek CSS for Dark Mode Aesthetics
st.markdown("""
<style>
    /* Styling headers */
    h1, h2, h3 {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        color: #F0F2F6;
    }
    
    /* Main app container */
    .stApp {
        background-color: #0E1117;
    }
    
    /* Sleek card container */
    .premium-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(5px);
        margin-bottom: 20px;
    }
    
    /* Code blocks */
    code {
        color: #FF79C6 !important;
    }
    
    /* Gradient subheadings */
    .gradient-text {
        background: linear-gradient(45deg, #FF79C6, #8BE9FD);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Helper AI Integrations -----------------
@st.cache_resource
def get_model():
    # Fallback to a mock model if Mistral API key is missing
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        st.warning("⚠️ MISTRAL_API_KEY not found in .env. Falling back to OpenAI if available.")
        if os.getenv("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model="gpt-3.5-turbo")
    return ChatMistralAI(model_name="mistral-small-2506")

try:
    Model = get_model()
    Parser = StrOutputParser()
except Exception as e:
    st.error(f"Failed to initialize LLM model: {e}")
    Model = None

# Custom weather tool logic
def getWeather_fn(City: str) -> str:
    API_KEY = os.getenv("OPENWEATHER_API_KEY")
    if not API_KEY:
        return f"Error: OPENWEATHER_API_KEY is missing in your .env configuration."
    URL = f"http://api.openweathermap.org/data/2.5/weather?q={City},IN&appid={API_KEY}&units=metric"
    try:
        Response = requests.get(URL)
        Data = Response.json()
        if str(Data.get("cod")) != "200":
            return f"Error: {Data.get('message', 'Could not fetch weather')}"
        Temp = Data["main"]["temp"]
        Desc = Data["weather"][0]["description"]
        return f"Weather in {City}: {Desc.capitalize()}, {Temp}°C"
    except Exception as e:
        return f"Error connecting to Weather API: {e}"

# Custom news tool logic
def getNews_fn(City: str):
    TAVILY_KEY = os.getenv("TAVILY_API_KEY")
    if not TAVILY_KEY:
        return f"Error: TAVILY_API_KEY is missing in your .env configuration."
    try:
        tClient = TavilyClient(api_key=TAVILY_KEY)
        clientResponse = tClient.search(
            query=f"Latest news about the {City}",
            topic="news",    
            search_depth="basic",
            max_results=3
        )
        if not clientResponse.get("results"):
            return f"No news found for {City}."
        
        News = []
        for Article in clientResponse.get("results", []):
            News.append({
                "Title": Article.get("title", ""),
                "Content": Article.get("content", ""),
                "URL": Article.get("url", "")
            })
        finalOutput = {
            "City": City,
            "newsCount": len(News),
            "News": News
        }
        return json.dumps(finalOutput, indent=4)
    except Exception as e:
        return f"Error fetching news: {e}"


# ----------------- SIDEBAR NAVIGATION -----------------
st.sidebar.markdown("<h1 style='text-align: center;'>🎛️ Navigation</h1>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Select Showcase Area",
    ["🏠 Home / Overview", "🔗 LCEL & Runnables", "🧰 Custom Tool Calling", "📰 News Summarizer", "🏙️ HITL City Agent"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔑 API Key Status Check")

# Display credentials status dynamically (WITHOUT showing the keys themselves)
keys = {
    "MISTRAL_API_KEY": "Mistral AI",
    "TAVILY_API_KEY": "Tavily Search",
    "OPENWEATHER_API_KEY": "OpenWeatherMap",
    "OPENAI_API_KEY": "OpenAI (Fallback)"
}
for key, name in keys.items():
    if os.getenv(key):
        st.sidebar.success(f"✔️ {name} Active")
    else:
        st.sidebar.error(f"❌ {name} Inactive")

# ----------------- PAGE 1: HOME -----------------
if page == "🏠 Home / Overview":
    st.markdown("<h1>🚀 LangChain Runnables & Agents <span class='gradient-text'>Dashboard</span></h1>", unsafe_allow_html=True)
    
    st.markdown("""
    Welcome to the companion interactive dashboard for your LangChain project! This application exposes your 
    underlying scripts and LangChain pipelines as a high-fidelity web experience. 
    
    Here, you can run and visualize all the backend AI mechanics in real-time.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
        st.markdown("### 🧩 Core Architecture Components")
        st.markdown("""
        *   **LangChain Expression Language (LCEL)**: Connecting prompts, LLMs, and parsers elegantly with `|`.
        *   **Dynamic Tool Bindings**: Declaring functions that LLMs can call dynamically depending on query intent.
        *   **Human-in-the-Loop (HITL) Interceptors**: Interactive gates ensuring users authorize API calls.
        *   **Multi-API Pipelines**: Combining Mistral LLMs, Tavily Web Search, and OpenWeatherMap APIs.
        """)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
        st.markdown("### 📂 Project Repository Tree")
        st.code("""
├── app.py                  # Streamlit Web Frontend (This dashboard)
├── sequenceRunnables.py    # LCEL Sequential/Parallel pipelines
├── toolCalling.py          # Custom word counting tool bind
├── newSummerizer.py        # Tavily search-and-summarize script
├── cityAgent.py            # Multi-tool agent with HITL middleware
├── requirements.txt        # Virtual environment dependencies
├── .env.example            # Environment variable template
└── .gitignore              # Protects secrets from leaking
        """, language="text")
        st.markdown("</div>", unsafe_allow_html=True)

# ----------------- PAGE 2: LCEL & RUNNABLES -----------------
elif page == "🔗 LCEL & Runnables":
    st.markdown("<h2>🔗 LCEL & Runnables <span class='gradient-text'>Showcase</span></h2>", unsafe_allow_html=True)
    st.write("This tab mimics the workflows defined in `sequenceRunnables.py` using `RunnableParallel` and `RunnablePassthrough`.")
    
    if not Model:
        st.error("LLM model failed to initialize. Check your API keys.")
    else:
        st.markdown("### 1. Parallel Explainer (`RunnableParallel`)")
        st.caption("Concurrently runs two prompts (Concise vs Detailed) through the model using a parallel LCEL pipeline.")
        
        topic = st.text_input("Enter Topic for Parallel Explanations:", "Quantum Computing")
        
        if st.button("Explain Concurrently", key="parallel_btn"):
            with st.spinner("Processing concurrent LCEL pipelines..."):
                promptShort = ChatPromptTemplate.from_messages([
                    ("system", "You are a Qualified Being in Anyfield. Explain any Topic in Short and Concised Form"),
                    ("human", "Explain me this {Topic}")
                ])
                promptDetail = ChatPromptTemplate.from_messages([
                    ("system", "You are a Qualified Being in Anyfield. Explain any Topic in Detailed and Simple Terms"),
                    ("human", "Explain me this {Topic}")    
                ])
                
                # Compose LCEL RunnableParallel pipeline
                Pipeline = RunnableParallel({
                    "Short": RunnableLambda(lambda x: x["Short"])|promptShort|Model|Parser,
                    "Detail": RunnableLambda(lambda x: x["Detail"])|promptDetail|Model|Parser
                })
                
                results = Pipeline.invoke({"Short": topic, "Detail": topic})
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
                    st.markdown("#### ⚡ Concise Explanation")
                    st.write(results["Short"])
                    st.markdown("</div>", unsafe_allow_html=True)
                with col2:
                    st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
                    st.markdown("#### 📝 Detailed & Simple Terms")
                    st.write(results["Detail"])
                    st.markdown("</div>", unsafe_allow_html=True)
                    
        st.markdown("---")
        st.markdown("### 2. Code Explainer Pipeline (`RunnablePassthrough`)")
        st.caption("Sends a programming topic to an LLM to generate code, and uses a passthrough to simultaneously feed that generated code to an explanation prompt.")
        
        code_topic = st.text_input("Enter Python task:", "Please write a code of Palindrome in Python")
        
        if st.button("Generate & Explain Code", key="passthrough_btn"):
            with st.spinner("Executing sequential passthrough chain..."):
                codePrompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a code generator. Output ONLY raw executable code. No markdown wrapper, no explanations."),
                    ("human", "{topic}")
                ])
                
                explainerPrompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a helpful assistant who explains code in simple terms"),
                    ("human", "Explain the following code in simple words:\n{code}")
                ])
                
                seq = codePrompt | Model | Parser 
                seq2 = RunnableParallel({
                    "code": RunnablePassthrough(),
                    "explanation": explainerPrompt | Model | Parser
                })
                
                chain = seq | seq2
                result = chain.invoke({"topic": code_topic})
                
                st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
                st.markdown("#### 💻 Generated Code")
                st.code(result['code'], language="python")
                st.markdown("</div>", unsafe_allow_html=True)
                
                st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
                st.markdown("#### 💡 Explanation")
                st.write(result['explanation'])
                st.markdown("</div>", unsafe_allow_html=True)

# ----------------- PAGE 3: CUSTOM TOOL CALLING -----------------
elif page == "🧰 Custom Tool Calling":
    st.markdown("<h2>🧰 Custom Tool Calling <span class='gradient-text'>Showcase</span></h2>", unsafe_allow_html=True)
    st.write("Based on `toolCalling.py`. It showcases custom function decorators and visualizes the complete conversational routing.")
    
    if not Model:
        st.error("LLM model failed to initialize.")
    else:
        text_input = st.text_area("Enter some text for the Word Counter Tool:", "Building custom agents with LangChain and Streamlit is amazingly fun!")
        
        if st.button("Run Tool-Calling Loop"):
            with st.spinner("Model analyzing text and determining tool execution..."):
                # Declare custom word count tool
                @tool
                def noOfWords(text: str) -> int:
                    """Count the Number of Words in a String."""
                    return len(text.split())
                
                toolModel = Model.bind_tools([noOfWords])
                
                messages = []
                messages.append(HumanMessage(content=text_input))
                
                # Invoke model bound with tool
                response = toolModel.invoke(text_input)
                messages.append(response)
                
                tool_called = False
                tool_output = None
                
                if response.tool_calls:
                    tool_called = True
                    tool_call = response.tool_calls[0]
                    # Invoke actual function
                    tool_output = noOfWords.invoke(tool_call)
                    messages.append(tool_output)
                    
                    # Final synthesis
                    final_response = Model.invoke(messages)
                    messages.append(final_response)
                else:
                    final_response = response
                
                st.markdown("### 💬 Final Response")
                st.info(final_response.content)
                
                st.markdown("---")
                st.markdown("### 🧭 Route Followed (LLM Message Flow)")
                st.write("This diagram displays the history of messages exchanged behind the scenes:")
                
                for idx, msg in enumerate(messages):
                    if isinstance(msg, HumanMessage):
                        st.markdown(f"**Step {idx+1}: 👤 Human Input**")
                        st.code(msg.content)
                    elif isinstance(msg, AIMessage) and msg.tool_calls:
                        st.markdown(f"**Step {idx+1}: 🤖 AI Decision (Requests Tool Call)**")
                        st.json(msg.tool_calls)
                    elif isinstance(msg, ToolMessage):
                        st.markdown(f"**Step {idx+1}: 🧰 Tool Execution Output**")
                        st.success(f"Tool Result: {msg.content}")
                    elif isinstance(msg, AIMessage):
                        st.markdown(f"**Step {idx+1}: 🤖 AI Synthesizes Final Answer**")
                        st.code(msg.content)

# ----------------- PAGE 4: NEWS SUMMARIZER -----------------
elif page == "📰 News Summarizer":
    st.markdown("<h2>📰 News Summarizer <span class='gradient-text'>Pipeline</span></h2>", unsafe_allow_html=True)
    st.write("Based on `newSummerizer.py`. It uses a Tavily search tool dynamically in an LCEL chain to find and summarize news.")
    
    if not os.getenv("TAVILY_API_KEY"):
        st.error("Please add `TAVILY_API_KEY` to your `.env` file to use this feature.")
    elif not Model:
        st.error("LLM model failed to initialize.")
    else:
        news_query = st.text_input("Enter Topic/News to Search & Summarize:", "Latest AI discoveries in 2026")
        
        if st.button("Summarize News"):
            with st.spinner("Fetching live web results and summarizing..."):
                from langchain_tavily import TavilySearch
                searchTool = TavilySearch(max_results=5)
                
                prompt = ChatPromptTemplate.from_template(
                    """
                    You are a Helpful Assistant.
                    Summarize the News in Clean and Clear Bullet Points.
                    
                    News: {News}
                    """
                )
                
                # Combine search and summarization as an LCEL RunnableParallel pipeline
                Pipeline = RunnableParallel({
                    "Summary": searchTool | RunnableLambda(lambda searchResults: {"News": searchResults}) | prompt | Model | Parser
                })
                
                result = Pipeline.invoke({"query": news_query})
                
                st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
                st.markdown("### 📝 Summarized Bullet Points")
                st.write(result["Summary"])
                st.markdown("</div>", unsafe_allow_html=True)

# ----------------- PAGE 5: CITY AGENT (HITL) -----------------
elif page == "🏙️ HITL City Agent":
    st.markdown("<h2>🏙️ City Agent with <span class='gradient-text'>Human-in-the-Loop</span></h2>", unsafe_allow_html=True)
    st.write("Inspired by `cityAgent.py`. This simulates an agent capable of calling OpenWeatherMap and Tavily APIs, using interactive visual approval dialogs.")
    
    city = st.text_input("Enter City:", "Bhubaneswar")
    query = st.text_input("Enter Query for City Agent:", "Should I bring an umbrella, and what is the latest news happening here?")
    
    # Session state to hold agent progress
    if "agent_step" not in st.session_state:
        st.session_state.agent_step = "idle"
        st.session_state.pending_tools = []
        st.session_state.agent_history = []
        st.session_state.org_prompt = ""

    # Reset State button
    if st.button("Reset Agent State"):
        st.session_state.agent_step = "idle"
        st.session_state.pending_tools = []
        st.session_state.agent_history = []
        st.session_state.org_prompt = ""
        st.rerun()

    # Step 1: Initial user trigger
    if st.session_state.agent_step == "idle":
        if st.button("Ask City Agent"):
            with st.spinner("Agent initializing weather & news logic..."):
                prompt_tpl = ChatPromptTemplate.from_template(
                    "You are a City Agent. Answer the Query as Best as you can.\nCity: {City}\nQuery: {query}"
                )
                
                # Define tools to bind to model
                @tool
                def getWeather(City: str) -> str:
                    """Get Current Weather of a City"""
                    return getWeather_fn(City)

                @tool
                def getNews(City: str) -> str:
                    """Get Latest News of a City"""
                    return getNews_fn(City)

                toolsModel = Model.bind_tools([getWeather, getNews])
                
                finalPrompt = prompt_tpl.format(City=city, query=query)
                st.session_state.org_prompt = finalPrompt
                
                # Initialize agent messages
                messages = [HumanMessage(content=finalPrompt)]
                ai_response = toolsModel.invoke(finalPrompt)
                messages.append(ai_response)
                
                st.session_state.agent_history = messages
                
                if ai_response.tool_calls:
                    # Agent wants to execute tools, we intercept them to request user approval (HITL)
                    st.session_state.pending_tools = ai_response.tool_calls
                    st.session_state.agent_step = "awaiting_approval"
                    st.rerun()
                else:
                    st.session_state.agent_step = "completed"
                    st.rerun()

    # Step 2: HITL Gate (Awaiting User Consent)
    if st.session_state.agent_step == "awaiting_approval":
        st.markdown("<div class='premium-card' style='border: 1px solid #FFA500;'>", unsafe_allow_html=True)
        st.markdown("### 🛑 Human-in-the-Loop Intercepted Tool Request!")
        st.write("The City Agent wants to call the following external tools. Do you authorize this action?")
        
        for tool_call in st.session_state.pending_tools:
            st.code(f"Tool Name: '{tool_call['name']}'\nArguments: {json.dumps(tool_call['args'])}")
            
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🟢 Approve Execution", use_container_width=True):
                # Run the tools and proceed
                with st.spinner("Executing approved tools..."):
                    messages = st.session_state.agent_history
                    for tool_call in st.session_state.pending_tools:
                        if tool_call["name"] == "getWeather":
                            res_str = getWeather_fn(tool_call["args"]["City"])
                        elif tool_call["name"] == "getNews":
                            res_str = getNews_fn(tool_call["args"]["City"])
                        else:
                            res_str = f"Unknown tool: {tool_call['name']}"
                        
                        tool_msg = ToolMessage(content=res_str, tool_call_id=tool_call["id"])
                        messages.append(tool_msg)
                        
                    # Final synthesis
                    final_response = Model.invoke(messages)
                    messages.append(final_response)
                    
                    st.session_state.agent_history = messages
                    st.session_state.agent_step = "completed"
                    st.session_state.pending_tools = []
                    st.rerun()
                    
        with col2:
            if st.button("🔴 Deny & Terminate Execution", use_container_width=True):
                messages = st.session_state.agent_history
                for tool_call in st.session_state.pending_tools:
                    tool_msg = ToolMessage(content="Tool call denied by user.", tool_call_id=tool_call["id"])
                    messages.append(tool_msg)
                
                final_response = Model.invoke(messages)
                messages.append(final_response)
                
                st.session_state.agent_history = messages
                st.session_state.agent_step = "completed"
                st.session_state.pending_tools = []
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    # Step 3: Finished Result
    if st.session_state.agent_step == "completed":
        st.markdown("<div class='premium-card'>", unsafe_allow_html=True)
        st.markdown("### 🤖 Agent Response")
        final_answer = st.session_state.agent_history[-1].content
        st.info(final_answer)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Show full routing details
        with st.expander("🔍 View Complete agent message history"):
            for idx, msg in enumerate(st.session_state.agent_history):
                if isinstance(msg, HumanMessage):
                    st.write(f"🧑 **Human Message:** `{msg.content}`")
                elif isinstance(msg, AIMessage) and msg.tool_calls:
                    st.write(f"🤖 **AI Message (Tool Call Request):**")
                    st.json(msg.tool_calls)
                elif isinstance(msg, ToolMessage):
                    st.write(f"🧰 **Tool Message Result:**")
                    st.code(msg.content)
                elif isinstance(msg, AIMessage):
                    st.write(f"🤖 **AI Message (Final Answer):** `{msg.content}`")
