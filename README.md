# xAI Agent

Agent using LangGraph + LiteLLM with xAI (Grok).

## Setup

```bash
# Install dependencies
uv sync

# Set API key
export XAI_API_KEY=your_key_here

# Optional (for tools)
export SERPAPI_API_KEY=your_key_here
export FIRECRAWL_API_KEY=your_key_here
```

## Usage

### Without tools (default)
```bash
# Single prompt
uv run python main.py --prompt "Tell me about Lionel Messi"

# With CSV dataset
uv run python main.py --csv data.csv --prompt "give me information about {{name}}"
```

### With tools enabled
```bash
uv run python main.py --prompt "Search for Lionel Messi" --with-tools

uv run python main.py --csv data.csv --prompt "give me information about {{name}}" --with-tools
```

### Options
- `--model`: Model to use (default: `xai/grok-2-latest`)
- `--csv`: Path to CSV file with dataset
- `--prompt`: Prompt template (use `{{column_name}}` for placeholders)
- `--limit`: Limit number of rows to process
- `--with-tools`: Enable tools (web_search, web_scrape, final_answer)

## Tools (optional)

When `--with-tools` is enabled:
- **web_search**: Google search via SerpAPI
- **web_scrape**: Website scraping via FireCrawl
- **final_answer**: Structured final response
