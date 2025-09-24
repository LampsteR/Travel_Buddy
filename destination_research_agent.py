from typing import List, Iterator 

from agno.agent import Agent, RunOutputEvent
from agno.models.groq import Groq
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.exa import ExaTools
from agno.tools.trafilatura import TrafilaturaTools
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
    - Do NOT generate function calls manually
    - Let the system handle all tool calls automatically
    - Focus only on providing comprehensive responses
    - Do not include any function call syntax in your response
    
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

def main():
    print("🌍 Welcome to Travel Buddy - Destination Research Agent!")
    print("=" * 60)
    print("Ask me about any travel destination, attractions, or places to visit!")
    print("Type 'quit', 'exit', or 'q' to stop the program.")
    print("=" * 60)
    
    while True:
        try:
            # Get user input
            user_query = input("\n🔍 What would you like to know about? ").strip()
            
            # Check for exit commands
            if user_query.lower() in ['quit', 'exit', 'q', '']:
                print("\n👋 Thanks for using Travel Buddy! Happy travels!")
                break
            
            print(f"\n🔎 Researching: {user_query}")
            print("-" * 50)
            
            # Run the agent with user input
            response = destination_research_agent.run(user_query)
            pprint_run_response(response)
            
        except KeyboardInterrupt:
            print("\n\n👋 Thanks for using Travel Buddy! Happy travels!")
            break
        except Exception as e:
            print(f"\n❌ An error occurred: {str(e)}")
            print("Please try again with a different query.")



if __name__ == "__main__":
    main()