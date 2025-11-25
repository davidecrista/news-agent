import os
from datapizza.agents.agent import Agent
from datapizza.clients.openai import OpenAIClient
from datapizza.tools import tool
from datapizza.tools.duckduckgo import DuckDuckGoSearchTool
from dotenv import load_dotenv
from datapizza.tools.mcp_client import MCPClient

# Access variables
load_dotenv()  # take environment variables
openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAIClient(api_key=openai_api_key, model="gpt-4.1")
fh_mcp_client = MCPClient(url="https://mcp.feedhive.com/", headers={"Authorization": f"Bearer {os.getenv('FH_MCP_API_KEY')}"})
fh_mcp_tools = fh_mcp_client.list_tools()
pippo = fh_mcp_tools[0]
print(f"Available MCP tools: {[tool for tool in fh_mcp_tools]}")

news_scout_agent_system_prompt = """
You are a helpful news scout.

Your job is to find up to ten relevant news on a topic, make a report of that news, and finally create a social media post about it.

Task breakdown
 - First, aggregate news headlines.
 - Out of those headlines, find the best that fit with the user wish.
 - Finally, you can pass that headline, along with any source-links, on to the next agent

Important
 - You ONLY job is to find and report the news
 - While a social media post is the end goal, your job is NOT to draft or outline the content.
"""

news_scout_agent = Agent(
    name="news_scout",
    client=client,
    system_prompt = news_scout_agent_system_prompt,
    tools=[DuckDuckGoSearchTool()]
)

news_reporter_agent_system_prompt = """
You are a helpful news reporter.

When given a set of news headlines, your job is to do comprehensive research about this set of news and create a news report that can be used to craft a social media post.

We don't want a summary of multiple urelated news. Your job is to pick the most suited news from the headlines you are given, do the research, and create ONE, cohesive, news report.

You should also find one great mage from one of the articles in your sources (either og-image or an image inside one of the articles itself) that we can use as a cover image.
"""
news_reporter_agent = Agent(
    name="news_reporter",
    client=client,
    system_prompt=news_reporter_agent_system_prompt,
    tools=[DuckDuckGoSearchTool()]
)

prompt_agent_system_prompt = """
You are a helpful prompt engineer.

Based on the news report created by the News Reporter agent, your job is to create a prompt in italian language that consists of two parts:

 - A description of the post we want to create.
 - The full news report.

Make sure to give it clear instructions and suggestions, such as angle, hook, what it means for the reader, a final question (if any). The news need to be factually correct. And the language of the post must be italian.
Use this structure for the final output:
{
    "prompt": <only the prompt>,
    "media_urls": <list of media URLs, including the cover image URL>
}

For example, when using the POST method, your request body would look like this:

{
  "prompt": "Create a post about the benefits of morning exercise",
  "media_urls": "https://example.com/workout-image.jpg"
}

Important:
Use the fh_mcp_tools to forward the final output. 
"""

prompt_agent = Agent(
    name="prompt_agent",
    client=client,
    system_prompt=prompt_agent_system_prompt,
    tools=fh_mcp_tools
)

news_scout_response = news_scout_agent.run("Find me news about last LLM models.")
news_reporter_response = news_reporter_agent.run(f"Create a report based on this news headlines: {news_scout_response.text}")
prompt_agent_response = prompt_agent.run(f"Create a prompt as specified in your instructions. The news report is: {news_reporter_response.text}")

print(prompt_agent_response.text)