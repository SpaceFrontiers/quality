#!/usr/bin/env python3
"""
Head-to-head response comparison script using LangChain and LLMs.

This script loads query-response data from multiple provider files and uses
LLMs to directly compare responses for the same query across providers,
determining which provider gives the best response for each dimension:
- Relevance: Which response better answers the query
- Diversity: Which response is richer and more comprehensive
- Trustness: Which response is more trustworthy

The output is the winner's name (or 'tie') for each dimension, not scores.

Usage:
    python compare_head_to_head.py --input file1.csv file2.csv \\
        --output comparisons.csv
    python compare_head_to_head.py --input perplexity.csv spacefrontiers.csv \\
        --output comparisons.csv --force
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_openai import ChatOpenAI
from tqdm import tqdm

load_dotenv()


class ResponseComparison(BaseModel):
    """Schema for response comparison output."""

    relevance_winner: str = Field(
        description=(
            "Name of the provider with the most relevant response, "
            "or 'tie' if equal"
        )
    )
    diversity_winner: str = Field(
        description=(
            "Name of the provider with the most diverse/comprehensive "
            "response, or 'tie' if equal"
        )
    )
    trustness_winner: str = Field(
        description=(
            "Name of the provider with the most trustworthy response, "
            "or 'tie' if equal"
        )
    )
    reasoning: str = Field(
        description=(
            "Detailed explanation comparing the responses and justifying "
            "the winners for each dimension"
        )
    )


class ResponseComparator:
    """Compares responses from different providers using LLMs."""

    def __init__(
        self,
        model_name: str = "google/gemini-2.0-flash-exp:free",
        temperature: float = 0.0,
    ):
        """Initialize the comparator with LLM configuration."""
        # Use OpenRouter API with OpenAI-compatible interface
        openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
        if not openrouter_api_key:
            raise ValueError(
                "OPENROUTER_API_KEY environment variable must be set"
            )

        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=openrouter_api_key,
            openai_api_base="https://openrouter.ai/api/v1",
        )

        # Create structured output LLM
        self.structured_llm = self.llm.with_structured_output(
            ResponseComparison
        )

        # Define the prompt template
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an expert at comparing search results and \
responses from different providers.

You will be given a query and responses from multiple providers. Your task \
is to determine which provider gives the BEST response for each of these \
three dimensions:

1. **Relevance**: Which response better answers the query?
   - Consider directness, completeness, and how well it addresses what \
was asked
   - Avoid penalizing longer responses if they're still focused and relevant
   - Choose 'tie' only if responses are truly equal in relevance

2. **Diversity**: Which response is richer and more comprehensive?
   - Consider breadth of coverage, multiple perspectives, additional context
   - More information is better IF it's relevant and useful
   - Choose 'tie' only if responses have similar comprehensiveness

3. **Trustness**: Which response is more trustworthy and reliable?
   - Consider evidence quality, source citations, factual accuracy
   - Look for specificity, data, and authoritative information
   - Choose 'tie' only if both are equally trustworthy

EVALUATION GUIDELINES:
- Be decisive. Prefer choosing a clear winner over declaring a tie.
- A response can win some dimensions and lose others.
- Don't assume longer = better or shorter = better. Judge on quality.
- If one response has a significant flaw (inaccuracy, irrelevance), it \
should lose that dimension.
- In your reasoning, explicitly compare the responses and explain why one \
is better for each dimension.
- Use the provider names exactly as given in the prompt.""",
                ),
                (
                    "human",
                    """Query: {query}

{provider_responses}

Compare these responses and determine which provider gives the best \
response for each dimension (relevance, diversity, trustness).
Use the exact provider names from above. Use 'tie' only if responses are \
truly equal in a dimension.""",
                ),
            ]
        )

        # Create the chain
        self.chain = self.prompt | self.structured_llm

    def compare(
        self, query: str, provider_responses: Dict[str, str]
    ) -> ResponseComparison:
        """Compare responses from different providers for a query."""
        # Format provider responses for the prompt
        formatted_responses = "\n\n".join(
            [
                f"**Provider: {provider}**\n{response}"
                for provider, response in provider_responses.items()
            ]
        )

        result = self.chain.invoke(
            {"query": query, "provider_responses": formatted_responses}
        )
        return result


def load_input_files(file_paths: List[str]) -> pd.DataFrame:
    """Load and combine multiple input files."""
    dfs = []

    for file_path in file_paths:
        if not os.path.exists(file_path):
            print(f"Warning: File {file_path} does not exist, skipping...")
            continue

        # Try to detect delimiter (CSV or TSV)
        with open(file_path, "r") as f:
            first_line = f.readline()
            delimiter = "\t" if "\t" in first_line else ","

        df = pd.read_csv(file_path, delimiter=delimiter)

        # Validate required columns
        required_cols = ["query_id", "query", "provider_name", "response"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(
                f"Warning: File {file_path} missing columns: "
                f"{missing_cols}, skipping..."
            )
            continue

        dfs.append(df[required_cols])
        print(f"Loaded {len(df)} rows from {file_path}")

    if not dfs:
        raise ValueError("No valid input files found!")

    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal rows loaded: {len(combined_df)}")

    return combined_df


def load_existing_comparisons(output_path: str) -> pd.DataFrame:
    """Load existing comparisons if the output file exists."""
    if os.path.exists(output_path):
        # Try to detect delimiter
        with open(output_path, "r") as f:
            first_line = f.readline()
            delimiter = "\t" if "\t" in first_line else ","

        df = pd.read_csv(output_path, delimiter=delimiter)
        print(f"Loaded {len(df)} existing comparisons from {output_path}")
        return df

    return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Head-to-head comparison of query-response pairs across "
            "providers using LLMs"
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help=(
            "Input file(s) containing query-response data from "
            "different providers"
        ),
    )
    parser.add_argument(
        "--output", "-o", required=True, help="Output file for comparisons"
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force re-comparison even if comparisons already exist",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="google/gemini-2.0-flash-exp:free",
        help=(
            "OpenRouter model to use "
            "(default: google/gemini-2.0-flash-exp:free, "
            "recommended: google/gemini-2.5-pro)"
        ),
    )
    parser.add_argument(
        "--temperature",
        "-t",
        type=float,
        default=0.0,
        help="Temperature for LLM (default: 0.0)",
    )

    args = parser.parse_args()

    # Load input data
    print("=" * 60)
    print("Loading input files...")
    print("=" * 60)
    input_df = load_input_files(args.input)

    # Group by query_id to find queries with multiple providers
    query_groups = input_df.groupby("query_id")

    # Filter to only queries that have responses from multiple providers
    queries_to_compare = []
    for query_id, group in query_groups:
        providers = group["provider_name"].unique()
        if len(providers) >= 2:
            query = group["query"].iloc[0]
            provider_responses = dict(
                zip(group["provider_name"], group["response"])
            )
            queries_to_compare.append(
                {
                    "query_id": query_id,
                    "query": query,
                    "providers": list(providers),
                    "provider_responses": provider_responses,
                }
            )

    if not queries_to_compare:
        print(
            "\nError: No queries found with responses from "
            "multiple providers!"
        )
        print(
            "Each query needs at least 2 different provider responses "
            "to compare."
        )
        return

    print(f"\nFound {len(queries_to_compare)} queries with multiple providers")
    providers_list = sorted(input_df["provider_name"].unique().tolist())
    print(f"Providers in dataset: {providers_list}")

    # Load existing comparisons
    existing_comparisons = load_existing_comparisons(args.output)

    # Initialize comparator
    print("\n" + "=" * 60)
    print(f"Initializing OpenRouter LLM comparator (model: {args.model})...")
    print("=" * 60)
    comparator = ResponseComparator(
        model_name=args.model, temperature=args.temperature
    )

    # Prepare results
    results = []

    # Determine which queries need comparison
    if args.force or existing_comparisons.empty:
        queries_to_process = queries_to_compare
        print(f"\nComparing all {len(queries_to_process)} queries...")
    else:
        # Filter out queries that already have comparisons
        existing_query_ids = set(existing_comparisons["query_id"])
        queries_to_process = [
            q
            for q in queries_to_compare
            if q["query_id"] not in existing_query_ids
        ]

        # Keep existing comparisons
        results.extend(existing_comparisons.to_dict("records"))

        print(f"\nFound {len(existing_comparisons)} existing comparisons")
        print(f"Comparing {len(queries_to_process)} new queries...")

    # Process each query
    print("\n" + "=" * 60)
    print("Comparing responses...")
    print("=" * 60)

    for query_data in tqdm(queries_to_process, total=len(queries_to_process)):
        try:
            comparison = comparator.compare(
                query_data["query"], query_data["provider_responses"]
            )

            results.append(
                {
                    "query_id": query_data["query_id"],
                    "query": query_data["query"],
                    "providers_compared": ", ".join(
                        sorted(query_data["providers"])
                    ),
                    "relevance_winner": comparison.relevance_winner,
                    "diversity_winner": comparison.diversity_winner,
                    "trustness_winner": comparison.trustness_winner,
                    "reasoning": comparison.reasoning,
                }
            )
        except Exception as e:
            print(f"\nError processing query_id {query_data['query_id']}: {e}")
            # Add placeholder values for failed comparisons
            results.append(
                {
                    "query_id": query_data["query_id"],
                    "query": query_data["query"],
                    "providers_compared": ", ".join(
                        sorted(query_data["providers"])
                    ),
                    "relevance_winner": None,
                    "diversity_winner": None,
                    "trustness_winner": None,
                    "reasoning": f"ERROR: {str(e)}",
                }
            )

    # Save results
    results_df = pd.DataFrame(results)

    # Detect output format from extension
    output_path = Path(args.output)
    if output_path.suffix in [".tsv", ".txt"]:
        results_df.to_csv(args.output, sep="\t", index=False)
    else:
        results_df.to_csv(args.output, index=False)

    print("\n" + "=" * 60)
    print(f"Results saved to {args.output}")
    print("=" * 60)

    # Print summary statistics
    print("\nSummary Statistics:")
    print("-" * 60)
    if not results_df.empty:
        for dimension in ["relevance", "diversity", "trustness"]:
            col_name = f"{dimension}_winner"
            if (
                col_name in results_df.columns
                and results_df[col_name].notna().any()
            ):
                print(f"\n{dimension.capitalize()} winners:")
                winner_counts = results_df[col_name].value_counts()
                for winner, count in winner_counts.items():
                    percentage = (count / len(results_df)) * 100
                    print(f"  {winner}: {count} ({percentage:.1f}%)")


if __name__ == "__main__":
    main()
