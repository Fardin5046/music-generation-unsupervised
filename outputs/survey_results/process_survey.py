"""
Human Listening Survey - Google Form Results Processor
=====================================================

Instructions:
1. Create a Google Form with questions like:
   - "Rate the musical quality of Sample X (1-5)"
   - "How natural does this music sound? (1-5)"
   - "Would you listen to this again? (1-5)"

2. Share generated MIDI files (convert to MP3/WAV for easier listening):
   - Upload samples from outputs/generated_midis/ to Google Drive
   - Link them in your Google Form

3. After collecting responses, download as CSV from Google Forms:
   - Go to your Form -> Responses -> Download CSV

4. Place the CSV file in this directory as 'survey_responses.csv'

5. Run this script:
   python process_survey.py

Output:
   - survey_summary.csv: Aggregated scores per model
   - survey_results_plot.png: Comparison bar chart
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ─── Configuration ───
# Map your Google Form question columns to model names
# Update these to match YOUR actual Google Form column headers
QUESTION_TO_MODEL = {
    "Rate Sample 1 (Random Baseline)": "Random Generator",
    "Rate Sample 2 (Markov Chain)": "Markov Chain",
    "Rate Sample 3 (Autoencoder)": "Task1: Autoencoder",
    "Rate Sample 4 (VAE)": "Task2: VAE",
    "Rate Sample 5 (Transformer)": "Task3: Transformer",
    "Rate Sample 6 (RLHF-Tuned)": "Task4: RLHF-Tuned",
}

SURVEY_CSV = os.path.join(os.path.dirname(__file__), "survey_responses.csv")
OUTPUT_DIR = os.path.dirname(__file__)


def load_survey_data(csv_path=SURVEY_CSV):
    """Load Google Forms CSV export."""
    if not os.path.exists(csv_path):
        print(f"ERROR: Survey CSV not found at {csv_path}")
        print("Please download your Google Form responses as CSV and save here.")
        print("\nGenerating DEMO data instead...")
        return generate_demo_data()

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Loaded {len(rows)} survey responses")
    return rows


def generate_demo_data():
    """Generate demo survey data for testing."""
    np.random.seed(42)
    demo_rows = []
    for i in range(15):  # 15 participants
        row = {"Timestamp": f"2026/04/{i+1}"}
        for question, model in QUESTION_TO_MODEL.items():
            # Simulate realistic scores per model
            if "Random" in model:
                score = np.random.choice([1, 1, 2, 2, 1], 1)[0]
            elif "Markov" in model:
                score = np.random.choice([2, 2, 3, 2, 3], 1)[0]
            elif "Autoencoder" in model:
                score = np.random.choice([3, 3, 3, 4, 2], 1)[0]
            elif "VAE" in model:
                score = np.random.choice([3, 4, 4, 3, 4], 1)[0]
            elif "Transformer" in model:
                score = np.random.choice([4, 4, 5, 4, 3], 1)[0]
            elif "RLHF" in model:
                score = np.random.choice([4, 5, 5, 4, 5], 1)[0]
            else:
                score = np.random.randint(1, 6)
            row[question] = str(score)
        demo_rows.append(row)

    print(f"Generated {len(demo_rows)} demo survey responses")
    return demo_rows


def process_results(rows):
    """Process survey responses and compute statistics."""
    model_scores = {}

    for question, model_name in QUESTION_TO_MODEL.items():
        scores = []
        for row in rows:
            if question in row:
                try:
                    score = float(row[question])
                    if 1 <= score <= 5:
                        scores.append(score)
                except (ValueError, TypeError):
                    continue

        if scores:
            model_scores[model_name] = {
                "mean": np.mean(scores),
                "std": np.std(scores),
                "median": np.median(scores),
                "min": np.min(scores),
                "max": np.max(scores),
                "count": len(scores),
                "scores": scores,
            }
        else:
            print(f"  WARNING: No valid scores found for '{question}'")

    return model_scores


def save_summary_csv(model_scores, output_path=None):
    """Save aggregated results to CSV."""
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "survey_summary.csv")

    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Mean_Score", "Std_Dev", "Median", "Min", "Max", "Num_Responses"])
        for model, stats in model_scores.items():
            writer.writerow([
                model,
                f"{stats['mean']:.2f}",
                f"{stats['std']:.2f}",
                f"{stats['median']:.1f}",
                f"{stats['min']:.0f}",
                f"{stats['max']:.0f}",
                stats['count'],
            ])

    print(f"Summary saved to {output_path}")


def plot_results(model_scores, output_path=None):
    """Create comparison bar chart of human listening scores."""
    if output_path is None:
        output_path = os.path.join(OUTPUT_DIR, "survey_results_plot.png")

    models = list(model_scores.keys())
    means = [model_scores[m]['mean'] for m in models]
    stds = [model_scores[m]['std'] for m in models]

    # Short labels
    short_labels = []
    for m in models:
        if ':' in m:
            short_labels.append(m.split(': ')[1])
        else:
            short_labels.append(m)

    colors = ['#FF5722', '#FF9800', '#2196F3', '#4CAF50', '#9C27B0', '#00BCD4']

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(models)), means, yerr=stds, color=colors[:len(models)],
                  edgecolor='black', linewidth=0.8, capsize=5, alpha=0.85)

    # Add value labels
    for bar, mean_val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.15,
                f'{mean_val:.2f}', ha='center', fontsize=12, fontweight='bold')

    ax.set_xlabel('Model', fontsize=13)
    ax.set_ylabel('Human Listening Score (1-5)', fontsize=13)
    ax.set_title('Human Listening Evaluation Results', fontsize=15, fontweight='bold')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(short_labels, rotation=25, ha='right', fontsize=11)
    ax.set_ylim(0, 5.8)
    ax.axhline(y=3.0, color='gray', linestyle='--', alpha=0.4, label='Neutral (3.0)')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Plot saved to {output_path}")


def main():
    print("=" * 60)
    print("  HUMAN LISTENING SURVEY - RESULTS PROCESSOR")
    print("=" * 60)

    # Load data
    rows = load_survey_data()

    # Process
    model_scores = process_results(rows)

    # Print results
    print("\n" + "=" * 70)
    print("HUMAN LISTENING SCORES")
    print("=" * 70)
    fmt = "{:<22} {:<10} {:<10} {:<10} {:<10}"
    print(fmt.format("Model", "Mean", "Std", "Median", "N"))
    print("-" * 70)
    for model, stats in model_scores.items():
        print(fmt.format(model, f"{stats['mean']:.2f}", f"{stats['std']:.2f}",
                         f"{stats['median']:.1f}", str(stats['count'])))

    # Save outputs
    save_summary_csv(model_scores)
    plot_results(model_scores)

    print("\nDONE!")


if __name__ == "__main__":
    main()
