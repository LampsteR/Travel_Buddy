from typing import List, Iterator 

from agno.agent import Agent, RunOutputEvent
from agno.models.groq import Groq
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.trafilatura import TrafilaturaTools
from agno.tools.wikipedia import WikipediaTools
from agno.tools.exa import ExaTools
from agno.utils.pprint import pprint_run_response
from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()

destination_research_agent = Agent(
    name="Destination Research Agent",
    model=Groq(
        id="llama-3.3-70b-versatile",
        max_tokens=4000,
        temperature=0.7
    ),
    instructions="""
    You are a Destination Research Agent. Your job is to research and provide information about travel destinations, attractions, landmarks, and cultural sites.
    
    IMPORTANT: 
    - Always use the TrafilaturaTools to scrape the web for the latest information
    - Always use the DuckDuckGoTools to search the web for the latest information
    - Then always combine both the information and provide a comprehensive response
    - Always provide the information in a structured manner with headings and bullet points
    
    """,
    store_events=True, 
    tools=[
        DuckDuckGoTools(),
        ExaTools(),
        TrafilaturaTools(),
    ],
    role="Destination Research Agent for travel and tourism",
    markdown=True,
)

# Run the agent with better output handling
try:
    print("🔍 Starting destination research...")
    response = destination_research_agent.run("suggest me good cafes in jaipur based on reviews. Only give me names and their rating")
    
    print("✅ SUCCESS: Agent completed successfully!")
    print("\n" + "="*80)
    print("📋 RESPONSE:")
    print("="*80)
    
    # Print the full response content
    print(response.content)
    
    # Also show response metadata
    print("\n" + "="*80)
    print("📊 RESPONSE METADATA:")
    print("="*80)
    print(f"Response type: {type(response)}")
    print(f"Content length: {len(response.content) if hasattr(response, 'content') else 'N/A'} characters")
    
    # Show events if available
    if hasattr(response, 'events') and response.events:
        print(f"Number of events: {len(response.events)}")
        for i, event in enumerate(response.events[:3]):  # Show first 3 events
            print(f"Event {i+1}: {type(event).__name__}")
    
except Exception as e:
    print(f"❌ ERROR: {e}")
    print("\n�� Trying with a simpler query...")
    try:
        response = destination_research_agent.run("Tell me about Jaipur tourist attractions")
        print("✅ SUCCESS on second attempt!")
        print(response.content)
    except Exception as e2:
        print(f"❌ Second attempt also failed: {e2}")