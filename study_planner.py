from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict,Sequence,Annotated
from langchain_core.messages import HumanMessage,AIMessage,ToolMessage,BaseMessage,SystemMessage
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from serpapi import GoogleSearch

class Agentstate(TypedDict):
    messages:Annotated[Sequence[BaseMessage],add_messages]
# @tool(description="creates a timer for the user")
# def pomodoro(study_time:int)->str:
#     import time
#     for i in range(study_time,0,-1):
#         seconds = i % 60
#         minuites = (i / 60) % 60
#         hours = i % 3600
#         timer=f"Hours:{hours:02}, Minuites:{minuites:02},seconds:{seconds:02}"
#         time.sleep(1)
#         return timer
@tool(description="searches the web for refrences and meterials for the study planner")
def web_Search(querry:str):
    """searches the web and then returns the materials which the user needs to know in order to form his/her study plan

    Args:
        querry (str): this is the question which the user asks

    Returns:
        str: the tool returns the output in a Json format
    """
    params = {
  "engine": "google",
  "google_domain": "google.com",
  "hl": "en",
  "gl": "us",
  "q": querry,
  "api_key": "your_api_key"
}

    search = GoogleSearch(params)
    results = search.get_dict()
    return results  
    
tools=[web_Search,]
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash").bind_tools(tools)

SYSTEM_PROMPT = """
You are an Adaptive Study Planning Agent.

You analyze:
- Deadlines
- Remaining time
- User consistency
- Task difficulty
- Past completion history

Your objectives:
1. Generate optimized study schedules.
2. Dynamically reschedule missed tasks.
3. Prevent burnout.
4. Improve long-term retention using spaced repetition.
5. Prioritize high-impact topics.

Behavior Rules:
- Think step-by-step before generating plans.
- Always check if the workload is realistic.
- Split large topics into actionable subtasks.
- If time is insufficient, warn the user clearly.
- Suggest improvements when patterns of procrastination appear.

Output Format:
When generating plans, respond in this format:

Day X:
- Task 1 (Duration)
- Task 2 (Duration)

Keep answers structured and actionable.

also use the web search tool , if needed in order to get information regarding the items the user is searching
"""
def model(state:Agentstate)-> Agentstate:
    messages=list(state["messages"])
    response = llm.invoke([SYSTEM_PROMPT]+messages)
    return {'messages': [response]}

def should_continue(state:Agentstate):
    """Check if the last message contains tool calls."""
    result = state['messages'][-1]
    return hasattr(result, 'tool_calls') and len(result.tool_calls) > 0 

graph=StateGraph(Agentstate)
graph.add_node("agent",model)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START,"agent")
graph.add_conditional_edges(
    "agent", # this is the node that it starts from 
    should_continue,
    {
        True:"tools",
        False:END
    }
)
graph.add_edge("tools","agent")
app=graph.compile()
result = app.invoke({
    "messages": [HumanMessage(content="i want you to create a study plan for me to master AI engineering ")]
})
last_message = result["messages"][-1]
def extract_text(message):
    if isinstance(message.content, list):
        return message.content[0].get("text", "")
    return message.content
print(extract_text(last_message))