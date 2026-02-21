import os
import operator
from ddgs import DDGS
from dotenv import load_dotenv
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

class ResearchState(TypedDict):
    topic : str
    plan : list[str]
    research_data: Annotated[list[str], operator.add]
    draft : str
    iteration_count : int

class Plan(BaseModel):
    queries: list[str] = Field(description="A list of 3 specific search queries to research the topic.")

class Review(BaseModel):
    is_complete: bool = Field(description="True if the draft is highly detailed and fully answers the topic. False otherwise.")
    missing_queries: list[str] = Field(description="If False, provide 1-2 new search queries to find missing info. Empty if True.")

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

def planner_node(state: ResearchState):
    print("\n[Planner]")
    planner_llm = llm.with_structured_output(Plan)
    prompt = f"You are a research planner. Create a search plan for this topic: {state['topic']}"
    
    result = planner_llm.invoke(prompt)
        
    return {"plan": result.queries, "iteration_count": 0, "research_data": []}

def researcher_node(state: ResearchState):
    print(f"\n[Researcher]")
    new_data = []
    
    with DDGS() as ddgs:
        for query in state["plan"]:
            results = ddgs.text(query, max_results=2)
            for r in results:
                new_data.append(f"Source: {r['href']}\nInfo: {r['body']}")
                
    return {"research_data": new_data}

def synthesizer_node(state: ResearchState):
    print("\n[Synthesizer]")
    data_str = "\n\n".join(state["research_data"])
    prompt = f"Topic: {state['topic']}\n\nResearch Data:\n{data_str}\n\nWrite a comprehensive, detailed report using ONLY the data provided."
    
    draft = llm.invoke(prompt).content
    return {"draft": draft}

def reviewer_node(state: ResearchState):
    print("\n[Reviewer]")
    reviewer_llm = llm.with_structured_output(Review)
    prompt = f"Topic: {state['topic']}\n\nDraft:\n{state['draft']}\n\nIs this draft complete? If not, what specific search queries do we need to run to fill the gaps?"
    
    result = reviewer_llm.invoke(prompt)
    
    new_plan = result.missing_queries if not result.is_complete else []
    
    return {
        "plan": new_plan,
        "iteration_count": state["iteration_count"] + 1
    }

def should_continue(state: ResearchState):
    if len(state["plan"]) == 0 or state["iteration_count"] >= 2:
        print("\nResearch complete")
        return END
    else:
        print(f"\nMissing info detected")
        return "researcher"
    
workflow = StateGraph(ResearchState)

workflow.add_node("planner", planner_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("synthesizer", synthesizer_node)
workflow.add_node("reviewer", reviewer_node)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "researcher")
workflow.add_edge("researcher", "synthesizer")
workflow.add_edge("synthesizer", "reviewer")

workflow.add_conditional_edges("reviewer", should_continue)

app = workflow.compile()

if __name__ == "__main__":
    topic = input("Enter a research topic: ")

    final_state = app.invoke({"topic": topic})
    
    print("\n" + "="*50)
    print("FINAL REPORT")
    print("="*50)
    print(final_state["draft"])