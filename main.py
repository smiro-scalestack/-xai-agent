"""
xAI Agent using LangGraph + LiteLLM with Grok.

By default runs WITHOUT tools (direct LLM response).
Use --with-tools to enable web_search, web_scrape, and final_answer tools.

Usage:
    # Without tools (default):
    XAI_API_KEY=your_key uv run python main.py --csv data.csv --prompt "give me information about {{name}}"

    # With tools enabled:
    XAI_API_KEY=your_key SERPAPI_API_KEY=your_key FIRECRAWL_API_KEY=your_key uv run python main.py --csv data.csv --prompt "give me information about {{name}}" --with-tools

    # Single prompt:
    XAI_API_KEY=your_key uv run python main.py --prompt "Search for Lionel Messi"
"""

import argparse
import csv
import json
import os
from datetime import datetime
from typing import Annotated, Literal

import litellm
import requests
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from serpapi import GoogleSearch
from typing_extensions import TypedDict

# Drop unsupported params automatically
litellm.drop_params = True


class AgentState(TypedDict):
    """Agent state with message history."""
    messages: Annotated[list[BaseMessage], add_messages]


# ============================================================================
# TOOLS
# ============================================================================

@tool("web_search")
def web_search(query: str) -> str:
    """Finds general knowledge information using Google search. Can also be used
    to augment more 'general' knowledge to a previous specialist query."""
    api_key = os.environ.get("SERPAPI_API_KEY")
    if not api_key:
        return "Error: SERPAPI_API_KEY environment variable not set"

    search = GoogleSearch({"engine": "google", "api_key": api_key, "q": query, "num": 5})

    try:
        raw = search.get_raw_json()
        results = json.loads(raw)
    except json.JSONDecodeError as e:
        return f"Error: invalid JSON returned from SerpAPI: {e}"

    if "organic_results" in results:
        organic_results = results["organic_results"]
        try:
            contexts = "\n---\n".join(["\n".join([x["title"], x["snippet"], x["link"]]) for x in organic_results])
        except KeyError as e:
            contexts = f"Error processing search results: Missing key {e}"
        except (TypeError, AttributeError) as e:
            contexts = f"Error processing search results: Unexpected data structure - {e}"
        return contexts

    if "error" in results:
        return f"{results['error']}"

    return "No results found for the given query."


@tool("web_scrape")
def web_scrape(url: str, prompt: str) -> str:
    """Scrape a given website (NOT social media) and return extracted information based on the given prompt."""

    # Check if url is not a social media profile
    if "linkedin.com" in url or "twitter.com" in url or "facebook.com" in url or "instagram.com" in url:
        return "This is a social media profile, not a website. Impossible to scrape"

    firecrawl_key = os.environ.get("FIRECRAWL_API_KEY")
    if not firecrawl_key:
        return "Error: FIRECRAWL_API_KEY environment variable not set"

    try:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {firecrawl_key}"}

        payload = {
            "url": url,
            "formats": ["markdown", "links"],
            "onlyMainContent": False,
            "excludeTags": ["<img>", "<script>", "<style>", "<iframe>"],
            "removeBase64Images": True,
        }

        response = requests.post("https://api.firecrawl.dev/v2/scrape", headers=headers, json=payload, timeout=30)

        if not response.ok:
            return "Error scraping website: The website is BROKEN, dont try it never again"

        result = response.json()
        markdown_content = result.get("data", {}).get("markdown", "")
        links_content = result.get("data", {}).get("links", "")

        unique_links = [link for link in links_content if link not in markdown_content]
        formatted_links = "\n".join([f"- {link}" for link in unique_links]) if unique_links else ""

        combined_content = markdown_content
        if formatted_links:
            combined_content += f"\n\n### Additional Links\n{formatted_links}"

        # Use xAI to extract info from scraped content
        xai_key = os.environ.get("XAI_API_KEY")
        chat = ChatLiteLLM(model="xai/grok-2-latest", temperature=0.0, model_kwargs={"api_key": xai_key}, max_retries=3)

        check_prompt = f"""
Given the following content and question, answer the following question.
Extract the relevant information in a simple and concise json format.
If no answer is found, return value as None.

**Question:**
{prompt}

**Scraped content:**
{combined_content}
        """

        messages = [HumanMessage(content=check_prompt)]
        completion = chat.invoke(messages)

        try:
            result = completion.content.strip()
            result = result.removeprefix("```json")
            result = result.removesuffix("```")
            result = result.strip()
            return str(result)
        except json.JSONDecodeError:
            return "Impossible to scrape this website"
    except Exception as e:
        return f"Error scraping website: {str(e)}"


class FinalAnswerInput(BaseModel):
    """Input schema for final answer."""
    reasoning: str = Field(description="Brief explanation of the reasoning behind the answer")
    answer: str = Field(description="The final answer to the user's question")


@tool(args_schema=FinalAnswerInput)
def final_answer(reasoning: str, answer: str) -> dict[str, str]:
    """Use this to provide the final response to the user. You MUST use this tool to end the conversation."""
    return {"reasoning": reasoning, "answer": answer}


# All available tools
TOOLS = [web_search, web_scrape, final_answer]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


# ============================================================================
# AGENT
# ============================================================================

def create_xai_llm(api_key: str | None = None, model: str = "xai/grok-2-latest") -> ChatLiteLLM:
    """Create a ChatLiteLLM instance configured for xAI."""
    key = api_key or os.environ.get("XAI_API_KEY")
    if not key:
        raise ValueError("XAI_API_KEY environment variable or api_key parameter required")

    return ChatLiteLLM(
        model=model,
        temperature=0.7,
        streaming=True,
        model_kwargs={"api_key": key},
    )


def create_agent(llm: ChatLiteLLM, max_iterations: int = 10, use_tools: bool = False):
    """Create a LangGraph agent."""

    llm_with_tools = llm.bind_tools(TOOLS) if use_tools else llm
    iteration_count = {"count": 0}

    async def call_model(state: AgentState) -> dict:
        """Call the LLM."""
        iteration_count["count"] += 1
        response = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: AgentState) -> Literal["tools", "end"]:
        """Decide whether to continue with tools or end."""
        messages = state["messages"]
        last_message = messages[-1]

        if iteration_count["count"] >= max_iterations:
            print(f"  [Warning] Max iterations ({max_iterations}) reached, ending.")
            return "end"

        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            for tool_call in last_message.tool_calls:
                if tool_call["name"] == "final_answer":
                    return "end"
            return "tools"
        return "end"

    async def call_tools(state: AgentState) -> dict:
        """Execute the tool calls from the last AI message."""
        messages = state["messages"]
        last_message = messages[-1]

        tool_messages = []
        if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
            return {"messages": []}

        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            print(f"  [Tool Call] {tool_name}({tool_args})")

            if tool_name in TOOLS_BY_NAME:
                try:
                    result = await TOOLS_BY_NAME[tool_name].ainvoke(tool_args)
                    result_str = str(result)
                    print(f"  [Tool Result] {result_str[:300]}{'...' if len(result_str) > 300 else ''}")
                except Exception as e:
                    result = f"Error: {e}"
                    print(f"  [Tool Error] {result}")
            else:
                result = f"Unknown tool: {tool_name}"

            tool_messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

        return {"messages": tool_messages}

    # Build the graph
    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", call_tools)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")

    return graph.compile(), iteration_count


# ============================================================================
# HELPERS
# ============================================================================

def render_prompt(template: str, row: dict[str, str]) -> str:
    """Replace {{column_name}} placeholders with values from the row."""
    result = template
    for key, value in row.items():
        result = result.replace(f"{{{{{key}}}}}", value)
    return result


def load_csv(filepath: str) -> list[dict[str, str]]:
    """Load CSV file and return list of row dictionaries."""
    rows = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


async def run_with_dataset(agent, prompt_template: str, dataset: list[dict[str, str]], iteration_counter: dict):
    """Run agent for each row in the dataset."""
    results = []

    for i, row in enumerate(dataset, 1):
        iteration_counter["count"] = 0
        prompt = render_prompt(prompt_template, row)

        print(f"\n{'='*60}")
        print(f"[Row {i}/{len(dataset)}] Input: {row}")
        print(f"[Row {i}/{len(dataset)}] Prompt: {prompt}")
        print("-" * 60)

        try:
            result = await agent.ainvoke({
                "messages": [HumanMessage(content=prompt)]
            })

            ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
            row_result = {"input": row, "prompt": prompt, "status": "success"}

            if ai_messages:
                last_msg = ai_messages[-1]
                if last_msg.content:
                    print(f"\n[Row {i}] Response: {str(last_msg.content)[:500]}")
                    row_result["response"] = str(last_msg.content)

                if last_msg.tool_calls:
                    for tc in last_msg.tool_calls:
                        if tc["name"] == "final_answer":
                            print(f"\n[Row {i}] Final Answer:")
                            print(f"  Reasoning: {tc['args'].get('reasoning', 'N/A')[:200]}")
                            print(f"  Answer: {tc['args'].get('answer', 'N/A')[:500]}")
                            row_result["final_answer"] = tc["args"]
            else:
                print(f"[Row {i}] No AI response received")
                row_result["status"] = "no_response"

            results.append(row_result)

        except Exception as e:
            print(f"[Row {i}] Error: {type(e).__name__}: {e}")
            results.append({"input": row, "prompt": prompt, "status": "error", "error": str(e)})
            import traceback
            traceback.print_exc()

    return results


# ============================================================================
# MAIN
# ============================================================================

async def main():
    """Run xAI agent."""
    parser = argparse.ArgumentParser(description="xAI Agent with LangGraph + LiteLLM")
    parser.add_argument("--model", default="xai/grok-2-latest", help="Model to use (default: xai/grok-2-latest)")
    parser.add_argument("--csv", help="Path to CSV file with dataset")
    parser.add_argument("--prompt", help="Prompt template (use {{column_name}} for placeholders)")
    parser.add_argument("--limit", type=int, help="Limit number of rows to process")
    parser.add_argument("--with-tools", action="store_true", help="Enable tools (web_search, web_scrape, final_answer)")
    args = parser.parse_args()

    print("=" * 60)
    print("xAI Agent (Grok) with LangGraph + LiteLLM")
    print(f"Model: {args.model}")
    use_tools = args.with_tools
    if use_tools:
        print("Tools: web_search, web_scrape, final_answer")
    else:
        print("Tools: DISABLED (direct LLM response)")
    print("=" * 60)

    # Create the LLM
    try:
        llm = create_xai_llm(model=args.model)
        print(f"LLM created: {llm.model}")
    except ValueError as e:
        print(f"Error: {e}")
        print("\nSet your API key:")
        print("  export XAI_API_KEY=your_key_here")
        return

    # Create the agent
    agent, iteration_counter = create_agent(llm, use_tools=use_tools)
    if use_tools:
        print(f"Agent created with tools: {[t.name for t in TOOLS]}")
    else:
        print("Agent created WITHOUT tools (direct LLM responses)")

    # Load dataset if provided
    if args.csv and args.prompt:
        print(f"Loading dataset from: {args.csv}")
        dataset = load_csv(args.csv)
        if args.limit:
            dataset = dataset[:args.limit]
        print(f"Loaded {len(dataset)} rows")
        print(f"Prompt template: {args.prompt}")
        print("-" * 60)

        results = await run_with_dataset(agent, args.prompt, dataset, iteration_counter)

        # Save results to JSON
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"results_{timestamp}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {output_file}")

        # Summary
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        success = sum(1 for r in results if r["status"] == "success")
        print(f"Total: {len(results)}, Success: {success}, Failed: {len(results) - success}")

    elif args.prompt:
        # Single prompt mode
        print(f"Running single prompt: {args.prompt}")
        print("-" * 60)
        iteration_counter["count"] = 0

        result = await agent.ainvoke({
            "messages": [HumanMessage(content=args.prompt)]
        })

        ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
        if ai_messages:
            last_msg = ai_messages[-1]
            if last_msg.content:
                print(f"\nResponse: {last_msg.content}")
            if last_msg.tool_calls:
                for tc in last_msg.tool_calls:
                    if tc["name"] == "final_answer":
                        print(f"\nFinal Answer:")
                        print(f"  Reasoning: {tc['args'].get('reasoning', 'N/A')}")
                        print(f"  Answer: {tc['args'].get('answer', 'N/A')}")
    else:
        print("\nUsage:")
        print("  With CSV:    --csv data.csv --prompt 'give me info about {{name}}'")
        print("  Single:      --prompt 'Search for Lionel Messi'")
        print("  With tools:  --with-tools")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
