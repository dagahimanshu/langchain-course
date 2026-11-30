from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

tavily = TavilyClient()


@tool
def search(query: str) -> str:
    """
    Tool that searched ovet the internet
    Args:
        query: The search query to execute
    Returns:
        The search results
    """
    print( f"Search results for {query}")
    return tavily.search(query)

llm = ChatOpenAI(model="gpt-4o-mini")
tools = [search]
agent = create_agent(
    model=llm,
    tools=tools
)


def main():
    result = agent.invoke({"messages": HumanMessage(content="search for 3 job posting for a 5+year experience jave engineer in Singapore on Linkedin and list their details")})
    print(result)

if __name__ == "__main__":
    main()
