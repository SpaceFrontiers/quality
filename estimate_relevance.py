#!/usr/bin/env python3
"""
Relevance estimation script using LangChain and LLMs.

This script loads query-response data from multiple files and uses LLMs to estimate:
- Relevance (1-5): How relevant is the response to the query
- Diversity (1-5): How rich the answer is, how many additional partially relevant parts it contains
- Trustness (1-5): How trustworthy the answer is

Usage:
    python estimate_relevance.py --input file1.csv file2.csv --output estimates.csv
    python estimate_relevance.py --input file1.csv --output estimates.csv --force
"""

import argparse
import os
from pathlib import Path
from typing import List

import pandas as pd
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_openai import ChatOpenAI
from tqdm import tqdm

load_dotenv()


class RelevanceEstimate(BaseModel):
    """Schema for relevance estimation output."""

    relevance: int = Field(
        description="How relevant is the response to the query. 1=non-relevant, 5=totally relevant",
        ge=1,
        le=5,
    )
    diversity: int = Field(
        description="How rich the answer is, how many additional partially relevant parts it contains. 1=poor, 5=very rich",
        ge=1,
        le=5,
    )
    trustness: int = Field(
        description="How trustworthy the answer is. 1=not trustworthy, 5=very trustworthy",
        ge=1,
        le=5,
    )
    reasoning: str = Field(description="Brief explanation of the ratings")


class RelevanceEstimator:
    """Estimates relevance of query-response pairs using LLMs."""

    def __init__(
        self,
        model_name: str = "google/gemini-2.0-flash-exp:free",
        temperature: float = 0.0,
    ):
        """Initialize the estimator with LLM configuration."""
        # Use OpenRouter API with OpenAI-compatible interface
        openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
        if not openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable must be set")

        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=openrouter_api_key,
            openai_api_base="https://openrouter.ai/api/v1",
        )

        # Create structured output LLM
        self.structured_llm = self.llm.with_structured_output(RelevanceEstimate)

        # Define the prompt template
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a HIGHLY CRITICAL expert at evaluating search results and responses. Your role is to be discriminating and use the FULL RANGE of scores (1-5). Most responses should score in the 2-4 range, with 5s being RARE and reserved only for truly exceptional responses.

BE CRITICAL and SELECTIVE. Look for flaws, gaps, and areas for improvement. A "good enough" response should get a 3 or 4, NOT a 5.

Evaluate each response on three dimensions:

1. **Relevance** (1-5): How well does the response answer the query?
   - 1: Completely irrelevant, doesn't address the query at all
   - 2: Barely relevant, touches on the topic but doesn't answer the query
   - 3: Adequately relevant, answers the core query but could be more direct or complete
   - 4: Very relevant, answers the query well with only minor gaps or slight verbosity
   - 5: RARE - Perfectly relevant, answers exactly what was asked with ideal brevity and completeness

2. **Diversity** (1-5): How rich and comprehensive is the response?
   - 1: Very narrow, single perspective or piece of information
   - 2: Limited scope, covers only the bare basics
   - 3: Adequate coverage, includes main points but could explore more facets
   - 4: Good diversity, covers multiple aspects though some perspectives may be missing
   - 5: RARE - Exceptional comprehensiveness with multiple relevant facets, no important aspects missed

3. **Trustness** (1-5): How trustworthy and reliable is the response?
   - 1: Highly suspicious, likely contains misinformation
   - 2: Questionable, lacks credibility or insufficient evidence
   - 3: Acceptable trustworthiness, seems reasonable but evidence could be stronger
   - 4: Trustworthy with good supporting evidence, minor verification concerns
   - 5: RARE - Impeccably trustworthy, authoritative sources, rigorous evidence, no credibility concerns

CRITICAL EVALUATION GUIDELINES:
- Use the full 1-5 scale. Don't cluster all scores at 4-5.
- A score of 5 should be EXCEPTIONAL and RARE (< 10% of responses).
- A score of 3 means "acceptable/adequate" - this is a common score for decent responses.
- Look for: unnecessary verbosity, missing nuances, lack of depth, weak sourcing, formatting issues.
- Compare against an ideal response, not just "is this good enough?"
- Be specific about shortcomings in your reasoning.

Provide your ratings and a detailed explanation highlighting both strengths AND weaknesses.""",
                ),
                (
                    "human",
                    """Query: {query}

Response: {response}

Please evaluate this response on relevance, diversity, and trustness.""",
                ),
            ]
        )

        # Create the chain
        self.chain = self.prompt | self.structured_llm

    def estimate(self, query: str, response: str) -> RelevanceEstimate:
        """Estimate relevance for a single query-response pair."""
        result = self.chain.invoke({"query": query, "response": response})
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
                f"Warning: File {file_path} missing columns: {missing_cols}, skipping..."
            )
            continue

        dfs.append(df[required_cols])
        print(f"Loaded {len(df)} rows from {file_path}")

    if not dfs:
        raise ValueError("No valid input files found!")

    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal rows to process: {len(combined_df)}")

    return combined_df


def load_existing_estimates(output_path: str) -> pd.DataFrame:
    """Load existing estimates if the output file exists."""
    if os.path.exists(output_path):
        # Try to detect delimiter
        with open(output_path, "r") as f:
            first_line = f.readline()
            delimiter = "\t" if "\t" in first_line else ","

        df = pd.read_csv(output_path, delimiter=delimiter)
        print(f"Loaded {len(df)} existing estimates from {output_path}")
        return df

    return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(
        description="Estimate relevance of query-response pairs using LLMs"
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help="Input file(s) containing query-response data",
    )
    parser.add_argument(
        "--output", "-o", required=True, help="Output file for estimates"
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force re-estimation even if estimates already exist",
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

    # Load existing estimates
    existing_estimates = load_existing_estimates(args.output)

    # Initialize estimator
    print("\n" + "=" * 60)
    print(f"Initializing OpenRouter LLM estimator (model: {args.model})...")
    print("=" * 60)
    estimator = RelevanceEstimator(model_name=args.model, temperature=args.temperature)

    # Prepare results dataframe
    results = []

    # Determine which rows need estimation
    if args.force or existing_estimates.empty:
        rows_to_process = input_df
        print(f"\nProcessing all {len(rows_to_process)} rows...")
    else:
        # Filter out rows that already have estimates
        existing_keys = set(
            zip(existing_estimates["query_id"], existing_estimates["provider_name"])
        )
        mask = ~input_df.apply(
            lambda row: (row["query_id"], row["provider_name"]) in existing_keys, axis=1
        )
        rows_to_process = input_df[mask]

        # Keep existing estimates
        results.extend(existing_estimates.to_dict("records"))

        print(f"\nFound {len(existing_estimates)} existing estimates")
        print(f"Processing {len(rows_to_process)} new rows...")

    # Process each row
    print("\n" + "=" * 60)
    print("Estimating relevance...")
    print("=" * 60)

    for idx, row in tqdm(rows_to_process.iterrows(), total=len(rows_to_process)):
        try:
            estimate = estimator.estimate(row["query"], row["response"])

            results.append(
                {
                    "query_id": row["query_id"],
                    "provider_name": row["provider_name"],
                    "relevance": estimate.relevance,
                    "diversity": estimate.diversity,
                    "trustness": estimate.trustness,
                    "reasoning": estimate.reasoning,
                }
            )
        except Exception as e:
            print(f"\nError processing query_id {row['query_id']}: {e}")
            # Add placeholder values for failed estimations
            results.append(
                {
                    "query_id": row["query_id"],
                    "provider_name": row["provider_name"],
                    "relevance": None,
                    "diversity": None,
                    "trustness": None,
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
        for col in ["relevance", "diversity", "trustness"]:
            if col in results_df.columns and results_df[col].notna().any():
                print(f"{col.capitalize()}:")
                print(f"  Mean: {results_df[col].mean():.2f}")
                print(f"  Median: {results_df[col].median():.2f}")
                print(f"  Std: {results_df[col].std():.2f}")
                print()


if __name__ == "__main__":
    main()
