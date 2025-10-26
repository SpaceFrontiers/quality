#!/usr/bin/env python3
"""
Generate example data for Space Frontiers quality evaluation.

This script uses the Space Frontiers conversation endpoint to generate
AI answers to a set of predefined queries and stores the results in a CSV
file for later relevance estimation.

Usage:
    # Basic usage (requires SPACE_FRONTIERS_API_KEY env var)
    python generate_example_data.py --output example_data.csv

    # Specify API key directly
    python generate_example_data.py \\
        --output example_data.csv --api-key YOUR_API_KEY

    # Use multiple sources
    python generate_example_data.py \\
        --output example_data.csv --sources library reddit telegram

    # Use single source
    python generate_example_data.py \\
        --output example_data.csv --sources library

    # Specify model and limit
    python generate_example_data.py \\
        --output example_data.csv \\
        --model google/gemini-2.5-flash --limit 50
"""

import argparse
import asyncio
import csv
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from spacefrontiers.clients import SearchApiClient
from spacefrontiers.clients.types import (
    ConversationRequest,
    LlmConfig,
)

# Load environment variables from .env file
load_dotenv()


def load_queries_from_csv(queries_file: str) -> list[tuple[int, str]]:
    """
    Load queries from a CSV file.

    Args:
        queries_file: Path to CSV file with query_id and query columns

    Returns:
        List of (query_id, query) tuples
    """
    df = pd.read_csv(queries_file)

    if 'query_id' not in df.columns or 'query' not in df.columns:
        raise ValueError(
            "queries CSV file must contain 'query_id' and "
            "'query' columns"
        )

    return list(zip(df['query_id'], df['query']))


async def query_space_frontiers(
    client: SearchApiClient,
    query: str,
    sources: list[str] = None,
    limit: int = 30,
    model_name: str = "auto",
) -> str:
    """
    Query Space Frontiers API using conversation endpoint.

    Args:
        client: SearchApiClient instance
        query: Search query string
        sources: List of sources to search in
            (library, reddit, telegram, youtube)
        limit: Number of results to retrieve for context
        model_name: LLM model to use for generating answers

    Returns:
        AI-generated answer to the query
    """
    if sources is None:
        sources = ["library"]

    # Build sources_filters dict from list of sources
    sources_filters = {source: {} for source in sources}

    conversation_request = ConversationRequest(
        query=query,
        llm_config=LlmConfig(model_name=model_name),
        sources_filters=sources_filters,
        limit=limit,
    )

    response = await client.post_conversations(conversation_request)

    return response.answer if response.answer else "No answer generated."


async def generate_data(
    api_key: str,
    queries: list[tuple[int, str]],
    output_path: str,
    sources: list[str] = None,
    limit: int = 30,
    model_name: str = "auto",
    base_url: str = "https://api.spacefrontiers.org",
):
    """
    Generate example data by querying Space Frontiers API.

    Args:
        api_key: Space Frontiers API key
        queries: List of (query_id, query) tuples to execute
        output_path: Path to output CSV file
        sources: List of sources to search in
        limit: Number of results per query for context
        model_name: LLM model to use for generating answers
        base_url: Base URL for Space Frontiers API
    """
    if sources is None:
        sources = ["library"]

    print("=" * 60)
    print("Generating example data for Space Frontiers")
    print(f"API Endpoint: {base_url}")
    print(f"Sources: {', '.join(sources)}")
    print(f"Model: {model_name}")
    print(f"Number of queries: {len(queries)}")
    print("=" * 60)

    results = []

    async with SearchApiClient(base_url=base_url, api_key=api_key) as client:
        print("\nQuerying Space Frontiers API...")

        for query_id, query in tqdm(queries, desc="Processing queries"):
            try:
                response = await query_space_frontiers(
                    client=client,
                    query=query,
                    sources=sources,
                    limit=limit,
                    model_name=model_name,
                )

                results.append(
                    {
                        "query_id": query_id,
                        "query": query,
                        "provider_name": "space-frontiers",
                        "response": response,
                    }
                )

            except Exception as e:
                print(f"\nError processing query '{query}': {e}")
                results.append(
                    {
                        "query_id": query_id,
                        "query": query,
                        "provider_name": "space-frontiers",
                        "response": f"ERROR: {str(e)}",
                    }
                )

    # Save results to CSV with proper escaping for newlines and quotes
    df = pd.DataFrame(results)

    # Detect output format from extension
    output_path_obj = Path(output_path)
    if output_path_obj.suffix in [".tsv", ".txt"]:
        df.to_csv(
            output_path,
            sep="\t",
            index=False,
            quoting=csv.QUOTE_ALL,
            doublequote=True,
        )
    else:
        df.to_csv(
            output_path,
            index=False,
            quoting=csv.QUOTE_ALL,
            doublequote=True,
        )

    print("\n" + "=" * 60)
    print(f"Results saved to {output_path}")
    print(f"Total queries processed: {len(results)}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate example data for Space Frontiers quality evaluation"
        )
    )
    parser.add_argument(
        "--output",
        "-o",
        default="example_data_spacefrontiers.csv",
        help=(
            "Output file path "
            "(default: example_data_spacefrontiers.csv)"
        ),
    )
    parser.add_argument(
        "--sources",
        "-s",
        nargs="+",
        default=["library", "reddit", "telegram", "youtube"],
        choices=["library", "reddit", "telegram", "youtube"],
        help=(
            "Sources to search in (default: library). "
            "Can specify multiple sources."
        ),
    )
    parser.add_argument(
        "--limit",
        "-l",
        type=int,
        default=30,
        help=(
            "Number of results to retrieve per query for context "
            "(default: 30)"
        ),
    )
    parser.add_argument(
        "--model",
        "-m",
        default="auto",
        help="LLM model to use for generating answers (default: auto)",
    )
    parser.add_argument(
        "--queries-file",
        "-f",
        default="queries.csv",
        help="CSV file containing queries (default: queries.csv)",
    )
    parser.add_argument(
        "--queries",
        "-q",
        nargs="+",
        help="Custom queries to use (overrides queries file)",
    )
    args = parser.parse_args()

    # Use custom queries if provided, otherwise load from file
    if args.queries:
        # Convert list of query strings to list of (id, query) tuples
        queries = [(i, q) for i, q in enumerate(args.queries, start=1)]
    else:
        queries = load_queries_from_csv(args.queries_file)

    # Get API key from args or environment
    api_key = os.getenv("SPACE_FRONTIERS_API_KEY")

    # Run async generation
    asyncio.run(
        generate_data(
            api_key=api_key,
            queries=queries,
            output_path=args.output,
            sources=args.sources,
            limit=args.limit,
            model_name=args.model,
        )
    )


if __name__ == "__main__":
    main()
