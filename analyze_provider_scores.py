#!/usr/bin/env python3
"""
Analyze and compare quality score metrics between different AI providers.

This script analyzes the estimates CSV file (with 1-5 scores) and compares
relevance, diversity, and trustness metrics across different providers
(Space Frontiers, Perplexity, etc.).

Usage:
    # Basic usage - print comparison table
    python analyze_provider_scores.py --input estimates.csv

    # Generate detailed report with statistics
    python analyze_provider_scores.py --input estimates.csv --detailed

    # Export comparison to CSV
    python analyze_provider_scores.py \\
        --input estimates.csv --output comparison_results.csv

    # Generate visualizations (requires matplotlib)
    python analyze_provider_scores.py \\
        --input estimates.csv --visualize --output-dir ./charts

    # Compare only specific providers
    python analyze_provider_scores.py \\
        --input estimates.csv --providers space-frontiers perplexity
"""

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd


def load_estimates(input_path: str) -> pd.DataFrame:
    """
    Load estimates CSV file.

    Args:
        input_path: Path to estimates CSV file

    Returns:
        DataFrame with estimates data
    """
    df = pd.read_csv(input_path)

    # Validate required columns
    required_cols = [
        "query_id",
        "provider_name",
        "relevance",
        "diversity",
        "trustness",
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {', '.join(missing_cols)}"
        )

    return df


def calculate_provider_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate statistics for each provider.

    Args:
        df: DataFrame with estimates data

    Returns:
        DataFrame with aggregated statistics per provider
    """
    metrics = ["relevance", "diversity", "trustness"]

    stats = []
    for provider in df["provider_name"].unique():
        provider_data = df[df["provider_name"] == provider]

        provider_stats = {
            "provider": provider,
            "total_queries": len(provider_data),
        }

        for metric in metrics:
            values = provider_data[metric].dropna()
            provider_stats.update(
                {
                    f"{metric}_mean": values.mean(),
                    f"{metric}_median": values.median(),
                    f"{metric}_std": values.std(),
                    f"{metric}_min": values.min(),
                    f"{metric}_max": values.max(),
                }
            )

        # Calculate overall score (average of all metrics)
        provider_stats["overall_mean"] = (
            provider_stats["relevance_mean"]
            + provider_stats["diversity_mean"]
            + provider_stats["trustness_mean"]
        ) / 3

        stats.append(provider_stats)

    return pd.DataFrame(stats).sort_values("overall_mean", ascending=False)


def print_comparison_table(stats_df: pd.DataFrame, detailed: bool = False):
    """
    Print formatted comparison table.

    Args:
        stats_df: DataFrame with provider statistics
        detailed: Whether to show detailed statistics
    """
    print("\n" + "=" * 80)
    print("PROVIDER COMPARISON")
    print("=" * 80)

    if detailed:
        # Detailed view with all statistics
        print("\nDetailed Statistics:")
        print("-" * 80)
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", None)
        print(stats_df.to_string(index=False))
    else:
        # Simplified view with mean scores
        print("\nMean Scores (1-5 scale):")
        print("-" * 80)
        simplified = stats_df[
            [
                "provider",
                "total_queries",
                "relevance_mean",
                "diversity_mean",
                "trustness_mean",
                "overall_mean",
            ]
        ].copy()
        simplified.columns = [
            "Provider",
            "Queries",
            "Relevance",
            "Diversity",
            "Trustness",
            "Overall",
        ]

        # Format numeric columns
        for col in ["Relevance", "Diversity", "Trustness", "Overall"]:
            simplified[col] = simplified[col].apply(lambda x: f"{x:.2f}")

        print(simplified.to_string(index=False))

    print("\n" + "=" * 80)


def print_query_level_comparison(
    df: pd.DataFrame, providers: Optional[list[str]] = None
):
    """
    Print query-by-query comparison between providers.

    Args:
        df: DataFrame with estimates data
        providers: Optional list of providers to compare
    """
    if providers:
        df = df[df["provider_name"].isin(providers)]

    # Pivot table for each metric
    metrics = ["relevance", "diversity", "trustness"]

    print("\n" + "=" * 80)
    print("QUERY-LEVEL COMPARISON")
    print("=" * 80)

    for metric in metrics:
        print(f"\n{metric.upper()}:")
        print("-" * 80)
        pivot = df.pivot(
            index="query_id", columns="provider_name", values=metric
        )
        print(pivot.to_string())

    print("\n" + "=" * 80)


def generate_visualizations(
    stats_df: pd.DataFrame, output_dir: str, df: pd.DataFrame
):
    """
    Generate comparison visualizations.

    Args:
        stats_df: DataFrame with provider statistics
        output_dir: Directory to save charts
        df: Original DataFrame with estimates data
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print(
            "\nWarning: matplotlib/seaborn not installed. "
            "Skipping visualizations."
        )
        print("Install with: pip install matplotlib seaborn")
        return

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Set style
    sns.set_theme(style="whitegrid")

    # 1. Bar chart comparing mean scores
    fig, ax = plt.subplots(figsize=(12, 6))
    metrics = ["relevance_mean", "diversity_mean", "trustness_mean"]
    x = range(len(stats_df))
    width = 0.25

    for i, metric in enumerate(metrics):
        label = metric.replace("_mean", "").capitalize()
        ax.bar(
            [p + width * i for p in x],
            stats_df[metric],
            width,
            label=label,
        )

    ax.set_xlabel("Provider", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean Score", fontsize=12, fontweight="bold")
    ax.set_title(
        "Provider Comparison - Mean Scores", fontsize=14, fontweight="bold"
    )
    ax.set_xticks([p + width for p in x])
    ax.set_xticklabels(stats_df["provider"])
    ax.legend()
    ax.set_ylim(0, 5.5)
    plt.tight_layout()
    plt.savefig(output_path / "mean_scores_comparison.png", dpi=300)
    plt.close()

    # 2. Overall score comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(stats_df["provider"], stats_df["overall_mean"], color="skyblue")
    ax.set_xlabel("Overall Mean Score", fontsize=12, fontweight="bold")
    ax.set_ylabel("Provider", fontsize=12, fontweight="bold")
    ax.set_title(
        "Overall Performance Comparison", fontsize=14, fontweight="bold"
    )
    ax.set_xlim(0, 5.5)

    # Add value labels
    for i, v in enumerate(stats_df["overall_mean"]):
        ax.text(v + 0.1, i, f"{v:.2f}", va="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path / "overall_comparison.png", dpi=300)
    plt.close()

    # 3. Distribution plots for each metric
    metrics = ["relevance", "diversity", "trustness"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for i, metric in enumerate(metrics):
        sns.boxplot(data=df, x="provider_name", y=metric, ax=axes[i])
        axes[i].set_title(
            f"{metric.capitalize()} Distribution", fontweight="bold"
        )
        axes[i].set_xlabel("Provider", fontweight="bold")
        axes[i].set_ylabel("Score", fontweight="bold")
        axes[i].set_ylim(0, 5.5)

    plt.tight_layout()
    plt.savefig(output_path / "distribution_comparison.png", dpi=300)
    plt.close()

    # 4. Heatmap of mean scores
    fig, ax = plt.subplots(figsize=(8, 6))
    heatmap_data = stats_df[
        ["provider", "relevance_mean", "diversity_mean", "trustness_mean"]
    ].set_index("provider")
    heatmap_data.columns = ["Relevance", "Diversity", "Trustness"]

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        vmin=1,
        vmax=5,
        ax=ax,
        cbar_kws={"label": "Score"},
    )
    ax.set_title(
        "Provider Performance Heatmap", fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(output_path / "heatmap_comparison.png", dpi=300)
    plt.close()

    print(f"\nVisualizations saved to: {output_path}")
    print("  - mean_scores_comparison.png")
    print("  - overall_comparison.png")
    print("  - distribution_comparison.png")
    print("  - heatmap_comparison.png")


def main():
    parser = argparse.ArgumentParser(
        description="Compare quality metrics between AI providers"
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input estimates CSV file",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output CSV file for comparison results (optional)",
    )
    parser.add_argument(
        "--detailed",
        "-d",
        action="store_true",
        help="Show detailed statistics (mean, median, std, min, max)",
    )
    parser.add_argument(
        "--visualize",
        "-v",
        action="store_true",
        help="Generate visualization charts (requires matplotlib)",
    )
    parser.add_argument(
        "--output-dir",
        default="./charts",
        help="Directory to save charts (default: ./charts)",
    )
    parser.add_argument(
        "--providers",
        "-p",
        nargs="+",
        help="Compare only specific providers",
    )
    parser.add_argument(
        "--query-level",
        "-q",
        action="store_true",
        help="Show query-by-query comparison",
    )
    args = parser.parse_args()

    # Load data
    print(f"Loading estimates from: {args.input}")
    df = load_estimates(args.input)

    # Filter by providers if specified
    if args.providers:
        df = df[df["provider_name"].isin(args.providers)]
        if df.empty:
            print(f"Error: No data found for providers: {args.providers}")
            return

    print(f"Loaded {len(df)} estimates from {df['provider_name'].nunique()} "
          f"provider(s)")

    # Calculate statistics
    stats_df = calculate_provider_stats(df)

    # Print comparison table
    print_comparison_table(stats_df, detailed=args.detailed)

    # Print query-level comparison if requested
    if args.query_level:
        print_query_level_comparison(df, args.providers)

    # Save to CSV if output specified
    if args.output:
        stats_df.to_csv(args.output, index=False)
        print(f"\nComparison results saved to: {args.output}")

    # Generate visualizations if requested
    if args.visualize:
        generate_visualizations(stats_df, args.output_dir, df)


if __name__ == "__main__":
    main()
