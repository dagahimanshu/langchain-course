from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent

# tool for our agent. Gives endless oppurtunity to our agent
# #tool decorator
from langchain.tools import tool
from langchain_core.messages import HumanMessage

# llm for our agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The url of the source")


class AgentResponse(BaseModel):
    """Schema for the response of the agent"""

    answer: str = Field(description="The agent's answer to the user's question")
    sources: List[Source] = Field(
        default_factory=list,
        description="List of sources used by the agent to answer the user's question",
    )


llm = ChatOpenAI(model="gpt-5.4-nano")
tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools)


def main():
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content="search for 3 job posting for a 5+year experience java backend engineer in Singapore, with work visa sponsorship on indeed.com and list their details"
            )
        },
        response_format=AgentResponse,
    )
    print(result)


if __name__ == "__main__":
    main()
