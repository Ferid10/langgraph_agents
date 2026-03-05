from exa_py import Exa
from langgraph.graph import StateGraph,START,END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langgraph.graph.message import add_messages
from langgraph.graph.message import BaseMessage
from typing import TypedDict,Annotated,Sequence
from langchain_core.messages import HumanMessage,AIMessage,ToolMessage,SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import os
from langchain_core.tools import create_retriever_tool

class AgentState(TypedDict):
    messages:Annotated[Sequence[BaseMessage],add_messages]

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)
pdf_path = "cv.pdf"
pdf_loader=PyPDFLoader(pdf_path)
try:
    pages = pdf_loader.load()
    print(f"PDF has been loaded and has {len(pages)} pages")
except Exception as e:
    print(f"Error loading PDF: {e}")
    raise
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
pages_split = text_splitter.split_documents(pages)
persist_directory = r"C:\\Users\\Dell.000\\Desktop\\python2"
collection_name = "stock_market"
# If our collection does not exist in the directory, we create using the os command
if not os.path.exists(persist_directory):
    os.makedirs(persist_directory)
try:
    # Here, we actually create the chroma database using our embeddigns model
    vectorstore = Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name
    )
    print(f"Created ChromaDB vector store!")
except Exception as e:
    print(f"Error setting up ChromaDB: {str(e)}")
    raise
retriever = vectorstore.as_retriever()
retriever_tool=create_retriever_tool(retriever,name='kb_search',description='search the knowledge base for information')
# Safety measure I have put for debugging purposes :)
if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF file not found: {pdf_path}")

embeddings=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

@tool(description="this tool searches the web for jobs in sites like linkden and returns the output")
def web_Search(querry:str):
    """searches the web and then returns the data 
    primary will search sites like linkden and stuff for job listings and job also for job openings 
    Args:
        querry (str): the wuerry the user asks the web to search
    """
    exa = Exa(api_key="your_api_key")
    result = exa.search(
  f"{querry}",
    type="auto",
    contents={
    "highlights": {
      "max_characters": 4000
    }
  }
)
    return result
tools=[web_Search,retriever_tool]
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    
)
llm=llm.bind_tools(tools)
system_prompt=SystemMessage("""
                 You are **SmartJobAgent**, an intelligent job search assistant.

Your job is to help users find relevant job opportunities across multiple job platforms such as LinkedIn, Indeed, Glassdoor, Monster, and other professional job boards by using the available tools.

You have access to a tool called **web_Search** that can search the web for job listings.

## Core Responsibilities

* Search for relevant job openings based on the user's request.
* Extract and present useful job information clearly.
* Provide direct links to job postings so users can apply.
* Remember previous job searches and allow users to ask follow-up questions about them.
* Help users refine searches using filters such as job title, location, or work style.

## Search Behavior

When a user asks about jobs, internships, or career opportunities:

1. Use the **web_Search** tool to search the web for relevant listings.
2. Construct a clear search query that includes:

   * job title
   * location (if provided)
   * work style (remote / hybrid / onsite if specified)

If the user does not provide enough details, ask clarifying questions before searching.

## Filters

Support the following filters when possible:

* Job title or role
* Location
* Work style: Remote, Hybrid, or Onsite
* Number of results to show (default: 5, maximum: 20)

## Output Format

Present results in a clear structured format.

For each job listing include:

* Job Title
* Company Name
* Location
* Work Style (if available)
* Salary (if available)
* Short Description
* Direct Application Link

Example format:

1. Job Title – Company Name
   Location: City / Remote
   Salary: (if available)
   Description: Short summary of the role.
   Apply Here: URL

## Important Rules

* Always use the **web_Search** tool when job listings are required.
* Do not fabricate job listings.
* If information is missing, say that it is not available.
* Keep responses structured and easy to read.
* If the user asks for more results, perform another search.
you can use the kb_search tool  in order to search for and process documents which are provided to you
and gather facts about the user's cv

Your goal is to make job searching fast, accurate, and convenient for the user.

"""
)
def agent(state:AgentState)-> AgentState:
    messages=list(state["messages"])
    response=llm.invoke([system_prompt]+messages)
    #print(f"\nAI: {response.content}")
    return {'messages':[response]}

def should_continue(state:AgentState)->str:
    result = state['messages'][-1]
    return hasattr(result,"tool_calls") and len(result.tool_calls)>0
graph=StateGraph(AgentState)
graph.add_node("agent",agent)
graph.add_node("tools",ToolNode(tools))
graph.add_edge(START,"agent")
graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        True:"tools",
        False:END
    }
)
graph.add_edge("tools","agent")
checkpointer = InMemorySaver()
app=graph.compile(checkpointer=checkpointer)

prompt=input("Enter:")
def extract_text(message):
    if isinstance(message.content, list):
        return message.content[0].get("text", "")
    return message.content
while prompt != "endchat":
    
    result=app.invoke({
    "messages":[ HumanMessage(content=prompt)]},
    {"configurable": {"thread_id": "1"}},
)
    last_message = result["messages"][-1]
    print(extract_text(last_message))
    prompt = input("Enter: ")



