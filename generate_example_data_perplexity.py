#!/usr/bin/env python3
"""
Generate example data for Perplexity quality evaluation.

This script uses the Perplexity API to generate AI answers to a set of
predefined queries and stores the results in a CSV file for later relevance
estimation.

Usage:
    # Basic usage (requires PERPLEXITY_API_KEY env var)
    python generate_example_data_perplexity.py --output example_data.csv

    # Specify API key directly
    python generate_example_data_perplexity.py \\
        --output example_data.csv --api-key YOUR_API_KEY

    # Specify model
    python generate_example_data_perplexity.py \\
        --output example_data.csv --model sonar-pro

    # Use streaming
    python generate_example_data_perplexity.py \\
        --output example_data.csv --stream
"""

import argparse
import csv
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from perplexity import Perplexity
from tqdm import tqdm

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


def query_perplexity(
    client: Perplexity,
    query: str,
    model: str = "sonar-reasoning-pro",
    stream: bool = False,
) -> str:
    """
    Query Perplexity API using chat completions endpoint.

    Args:
        client: Perplexity client instance
        query: Search query string
        model: Model to use (sonar-pro, sonar, etc.)
        stream: Whether to use streaming

    Returns:
        AI-generated answer to the query
    """
    messages = [{"role": "user", "content": query}]

    if stream:
        # Streaming response
        response_text = ""
        stream_response = client.chat.completions.create(
            model=model, messages=messages, stream=True
        )
        for chunk in stream_response:
            if (
                chunk.choices
                and chunk.choices[0].delta
                and chunk.choices[0].delta.content
            ):
                response_text += chunk.choices[0].delta.content
        return response_text
    else:
        # Non-streaming response
        completion = client.chat.completions.create(
            model=model, messages=messages
        )
        return (
            completion.choices[0].message.content
            if completion.choices
            else "No answer generated."
        )


def generate_data(
    api_key: str,
    queries: list[tuple[int, str]],
    output_path: str,
    model: str = "sonar-reasoning-pro",
    stream: bool = False,
):
    """
    Generate example data by querying Perplexity API.

    Args:
        api_key: Perplexity API key
        queries: List of (query_id, query) tuples to execute
        output_path: Path to output CSV file
        model: Model to use for generating answers
        stream: Whether to use streaming
    """
    print("=" * 60)
    print("Generating example data for Perplexity")
    print(f"Model: {model}")
    print(f"Streaming: {stream}")
    print(f"Number of queries: {len(queries)}")
    print("=" * 60)

    results = []

    # Initialize client
    client = Perplexity(api_key=api_key)

    print("\nQuerying Perplexity API...")

    for query_id, query in tqdm(queries, desc="Processing queries"):
        try:
            response = query_perplexity(
                client=client,
                query=query,
                model=model,
                stream=stream,
            )

            results.append(
                {
                    "query_id": query_id,
                    "query": query,
                    "provider_name": "perplexity",
                    "response": response,
                }
            )

        except Exception as e:
            print(f"\nError processing query '{query}': {e}")
            results.append(
                {
                    "query_id": query_id,
                    "query": query,
                    "provider_name": "perplexity",
                    "response": f"ERROR: {str(e)}",
                }
            )

    # Save results to CSV with proper escaping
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
        description="Generate example data for Perplexity quality evaluation"
    )
    parser.add_argument(
        "--output",
        "-o",
        default="example_data_perplexity.csv",
        help="Output file path (default: example_data_perplexity.csv)",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="sonar-reasoning-pro",
        help=(
            "Model to use for generating answers "
            "(default: sonar-pro, options: sonar, sonar-pro)"
        ),
    )
    parser.add_argument(
        "--stream",
        "-s",
        action="store_true",
        help="Use streaming for responses",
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
    parser.add_argument(
        "--api-key",
        "-k",
        help="Perplexity API key (overrides PERPLEXITY_API_KEY env var)",
    )
    args = parser.parse_args()

    # Use custom queries if provided, otherwise load from file
    if args.queries:
        # Convert list of query strings to list of (id, query) tuples
        queries = [(i, q) for i, q in enumerate(args.queries, start=1)]
    else:
        queries = load_queries_from_csv(args.queries_file)

    # Get API key from args or environment
    api_key = args.api_key or os.getenv("PERPLEXITY_API_KEY")

    if not api_key:
        print(
            "Error: PERPLEXITY_API_KEY environment variable or "
            "--api-key argument is required"
        )
        return

    # Run generation
    generate_data(
        api_key=api_key,
        queries=queries,
        output_path=args.output,
        model=args.model,
        stream=args.stream,
    )


if __name__ == "__main__":
    main()
