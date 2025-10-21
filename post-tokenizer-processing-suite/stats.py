from pathlib import Path
from tokenizers import Tokenizer
from tqdm import tqdm
import numpy as np
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import pandas as pd
from wordcloud import WordCloud
import re

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def compute_stats(tokenizer: Tokenizer, dataset_path: Path):
    """
    Compute statistics for a dataset using the provided tokenizer.
    Returns a dictionary of stats and detailed data for plotting.
    """
    if not dataset_path.exists():
        logger.warning(f"Dataset not found: {dataset_path}")
        return None

    total_lines = 0
    total_tokens = 0
    total_words = 0
    total_chars = 0
    sentence_lengths = []  # in tokens
    sentence_lengths_words = []  # in words
    word_lengths = []      # in chars
    tokens_per_word = []
    chars_per_word = []
    word_freq = Counter()
    token_freq = Counter()
    char_freq = Counter()
    
    # Sample sentences for analysis
    sample_sentences = []
    max_samples = 1000

    with open(dataset_path, "r", encoding="utf-8") as fin:
        for line_num, line in enumerate(tqdm(fin, desc=f"Stats {dataset_path.stem}")):
            line = line.strip()
            if not line:
                continue
            total_lines += 1
            words = line.split()
            n_words = len(words)
            n_chars = len(line)
            encoded = tokenizer.encode(line)
            n_tokens = len(encoded.ids)

            total_words += n_words
            total_chars += n_chars
            total_tokens += n_tokens
            sentence_lengths.append(n_tokens)
            sentence_lengths_words.append(n_words)
            
            # Character frequency analysis
            for char in line:
                char_freq[char] += 1

            # Store sample sentences for word clouds
            if line_num < max_samples:
                sample_sentences.append(line.lower())

            # Per-word stats
            for word in words:
                word_len = len(word)
                word_lengths.append(word_len)
                # Clean word for frequency analysis
                clean_word = re.sub(r'[^\w]', '', word.lower())
                if clean_word:
                    word_freq[clean_word] += 1
                
                # Tokenize word separately
                word_encoded = tokenizer.encode(word)
                word_tokens = len(word_encoded.ids)
                tokens_per_word.append(word_tokens)
                chars_per_word.append(word_len)
                
                # Token frequency analysis
                for token_id in word_encoded.ids:
                    token = tokenizer.decode([token_id])
                    token_freq[token] += 1

    stats = {
        "Total Sentences": total_lines,
        "Total Words": total_words,
        "Total Chars": total_chars,
        "Total Tokens": total_tokens,
        "Mean Sentence Length (tokens)": np.mean(sentence_lengths) if sentence_lengths else 0,
        "Mean Sentence Length (words)": np.mean(sentence_lengths_words) if sentence_lengths_words else 0,
        "Mean Word Length (chars)": np.mean(word_lengths) if word_lengths else 0,
        "Mean Tokens per Word": np.mean(tokens_per_word) if tokens_per_word else 0,
        "Mean Chars per Word": np.mean(chars_per_word) if chars_per_word else 0,
        "Median Tokens per Word": np.median(tokens_per_word) if tokens_per_word else 0,
        "Median Chars per Word": np.median(chars_per_word) if chars_per_word else 0,
        "Std Sentence Length (tokens)": np.std(sentence_lengths) if sentence_lengths else 0,
        "Std Sentence Length (words)": np.std(sentence_lengths_words) if sentence_lengths_words else 0,
        "90th Percentile Sentence Length": np.percentile(sentence_lengths, 90) if sentence_lengths else 0,
        "95th Percentile Sentence Length": np.percentile(sentence_lengths, 95) if sentence_lengths else 0,
        "Max Sentence Length": max(sentence_lengths) if sentence_lengths else 0,
        "Vocabulary Size": len(word_freq),
        "Unique Tokens": len(token_freq),
        "Unique Characters": len(char_freq),
    }
    
    # Additional data for plotting
    plot_data = {
        "sentence_lengths": sentence_lengths,
        "sentence_lengths_words": sentence_lengths_words,
        "word_lengths": word_lengths,
        "tokens_per_word": tokens_per_word,
        "chars_per_word": chars_per_word,
        "word_freq": word_freq,
        "token_freq": token_freq,
        "char_freq": char_freq,
        "sample_sentences": sample_sentences,
    }
    
    return stats, plot_data

def create_visualizations(dataset_name: str, stats: dict, plot_data: dict, output_dir: Path):
    """Create comprehensive visualizations for the dataset."""
    output_dir.mkdir(exist_ok=True)
    
    # Set up figure with subplots
    fig = plt.figure(figsize=(20, 24))
    fig.suptitle(f'Comprehensive Analysis: {dataset_name} Dataset', fontsize=16, fontweight='bold')
    
    # 1. Sentence Length Distribution (tokens)
    plt.subplot(4, 3, 1)
    plt.hist(plot_data["sentence_lengths"], bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(stats["Mean Sentence Length (tokens)"], color='red', linestyle='--', 
                label=f'Mean: {stats["Mean Sentence Length (tokens)"]:.1f}')
    plt.xlabel('Sentence Length (tokens)')
    plt.ylabel('Frequency')
    plt.title('Sentence Length Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Sentence Length Distribution (words)
    plt.subplot(4, 3, 2)
    plt.hist(plot_data["sentence_lengths_words"], bins=50, alpha=0.7, edgecolor='black', color='orange')
    plt.axvline(stats["Mean Sentence Length (words)"], color='red', linestyle='--',
                label=f'Mean: {stats["Mean Sentence Length (words)"]:.1f}')
    plt.xlabel('Sentence Length (words)')
    plt.ylabel('Frequency')
    plt.title('Sentence Length Distribution (Words)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3. Tokens per Word Distribution
    plt.subplot(4, 3, 3)
    plt.hist(plot_data["tokens_per_word"], bins=30, alpha=0.7, edgecolor='black', color='green')
    plt.axvline(stats["Mean Tokens per Word"], color='red', linestyle='--',
                label=f'Mean: {stats["Mean Tokens per Word"]:.2f}')
    plt.xlabel('Tokens per Word')
    plt.ylabel('Frequency')
    plt.title('Tokens per Word Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Word Length Distribution
    plt.subplot(4, 3, 4)
    plt.hist(plot_data["word_lengths"], bins=30, alpha=0.7, edgecolor='black', color='purple')
    plt.axvline(stats["Mean Word Length (chars)"], color='red', linestyle='--',
                label=f'Mean: {stats["Mean Word Length (chars)"]:.1f}')
    plt.xlabel('Word Length (characters)')
    plt.ylabel('Frequency')
    plt.title('Word Length Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Top 20 Most Frequent Words
    plt.subplot(4, 3, 5)
    top_words = dict(plot_data["word_freq"].most_common(20))
    words = list(top_words.keys())
    freqs = list(top_words.values())
    plt.barh(range(len(words)), freqs)
    plt.yticks(range(len(words)), words)
    plt.xlabel('Frequency')
    plt.title('Top 20 Most Frequent Words')
    plt.gca().invert_yaxis()
    
    # 6. Top 20 Most Frequent Characters
    plt.subplot(4, 3, 6)
    top_chars = dict(plot_data["char_freq"].most_common(20))
    chars = [repr(c) for c in top_chars.keys()]  # Use repr to show special chars
    char_freqs = list(top_chars.values())
    plt.bar(range(len(chars)), char_freqs)
    plt.xticks(range(len(chars)), chars, rotation=45)
    plt.xlabel('Characters')
    plt.ylabel('Frequency')
    plt.title('Top 20 Most Frequent Characters')
    
    # 7. Zipf's Law for Words
    plt.subplot(4, 3, 7)
    word_ranks = list(range(1, min(1000, len(plot_data["word_freq"])) + 1))
    word_frequencies = [freq for word, freq in plot_data["word_freq"].most_common(len(word_ranks))]
    plt.loglog(word_ranks, word_frequencies, 'b-', alpha=0.7)
    plt.xlabel('Rank (log scale)')
    plt.ylabel('Frequency (log scale)')
    plt.title("Zipf's Law: Word Frequency vs Rank")
    plt.grid(True, alpha=0.3)
    
    # 8. Tokens per Word vs Word Length
    plt.subplot(4, 3, 8)
    sample_indices = np.random.choice(len(plot_data["tokens_per_word"]), 
                                    size=min(5000, len(plot_data["tokens_per_word"])), 
                                    replace=False)
    sample_tokens = [plot_data["tokens_per_word"][i] for i in sample_indices]
    sample_chars = [plot_data["chars_per_word"][i] for i in sample_indices]
    plt.scatter(sample_chars, sample_tokens, alpha=0.5, s=1)
    plt.xlabel('Word Length (characters)')
    plt.ylabel('Tokens per Word')
    plt.title('Tokens per Word vs Word Length')
    plt.grid(True, alpha=0.3)
    
    # 9. Character Type Distribution
    plt.subplot(4, 3, 9)
    char_types = defaultdict(int)
    for char, freq in plot_data["char_freq"].items():
        if char.isalpha():
            char_types['Letters'] += freq
        elif char.isdigit():
            char_types['Digits'] += freq
        elif char.isspace():
            char_types['Whitespace'] += freq
        else:
            char_types['Punctuation'] += freq
    
    plt.pie(char_types.values(), labels=char_types.keys(), autopct='%1.1f%%')
    plt.title('Character Type Distribution')
    
    # 10. Sentence Length Box Plot
    plt.subplot(4, 3, 10)
    data_to_plot = [plot_data["sentence_lengths"], plot_data["sentence_lengths_words"]]
    plt.boxplot(data_to_plot, labels=['Tokens', 'Words'])
    plt.ylabel('Length')
    plt.title('Sentence Length Box Plot')
    plt.grid(True, alpha=0.3)
    
    # 11. Vocabulary Growth Curve
    plt.subplot(4, 3, 11)
    vocab_growth = []
    seen_words = set()
    step = max(1, len(plot_data["sample_sentences"]) // 100)
    for i in range(0, len(plot_data["sample_sentences"]), step):
        sentence = plot_data["sample_sentences"][i]
        words = sentence.split()
        seen_words.update(words)
        vocab_growth.append(len(seen_words))
    
    x_points = list(range(0, len(plot_data["sample_sentences"]), step))[:len(vocab_growth)]
    plt.plot(x_points, vocab_growth)
    plt.xlabel('Number of Sentences Processed')
    plt.ylabel('Unique Words Seen')
    plt.title('Vocabulary Growth Curve')
    plt.grid(True, alpha=0.3)
    
    # 12. Summary Statistics Table
    plt.subplot(4, 3, 12)
    plt.axis('off')
    summary_data = [
        ['Total Sentences', f"{stats['Total Sentences']:,}"],
        ['Total Words', f"{stats['Total Words']:,}"],
        ['Total Tokens', f"{stats['Total Tokens']:,}"],
        ['Vocabulary Size', f"{stats['Vocabulary Size']:,}"],
        ['Mean Sent. Length', f"{stats['Mean Sentence Length (tokens)']:.1f} tokens"],
        ['Mean Tokens/Word', f"{stats['Mean Tokens per Word']:.2f}"],
        ['Mean Word Length', f"{stats['Mean Word Length (chars)']:.1f} chars"],
        ['Compression Ratio', f"{stats['Total Tokens']/stats['Total Words']:.2f}"]
    ]
    
    table = plt.table(cellText=summary_data, 
                     colLabels=['Metric', 'Value'],
                     cellLoc='left',
                     loc='center',
                     colWidths=[0.6, 0.4])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    plt.title('Summary Statistics', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{dataset_name.lower()}_comprehensive_analysis.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create Word Cloud
    if plot_data["sample_sentences"]:
        try:
            text = ' '.join(plot_data["sample_sentences"])
            wordcloud = WordCloud(width=800, height=400, 
                                background_color='white',
                                max_words=200,
                                colormap='viridis').generate(text)
            
            plt.figure(figsize=(12, 6))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            plt.title(f'{dataset_name} Word Cloud', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig(output_dir / f'{dataset_name.lower()}_wordcloud.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            logger.warning(f"Could not generate word cloud for {dataset_name}: {e}")

def print_stats(dataset_name: str, stats: dict):
    print("\n" + "="*80)
    print(f"STATS FOR: {dataset_name}")
    print("="*80)
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key:<35}: {value:.4f}")
        else:
            print(f"  {key:<35}: {value}")
    print("="*80 + "\n")

def save_stats_to_file(dataset_name: str, stats: dict, plot_data: dict, output_dir: Path):
    """Save detailed statistics to text files."""
    output_dir.mkdir(exist_ok=True)
    
    # Save main statistics
    stats_file = output_dir / f"{dataset_name.lower()}_statistics.txt"
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write(f"COMPREHENSIVE STATISTICS FOR {dataset_name.upper()} DATASET\n")
        f.write("=" * 80 + "\n\n")
        
        # Basic statistics
        f.write("BASIC STATISTICS:\n")
        f.write("-" * 40 + "\n")
        for key, value in stats.items():
            if isinstance(value, float):
                f.write(f"{key:<35}: {value:.4f}\n")
            else:
                f.write(f"{key:<35}: {value:,}\n")
        
        # Distribution statistics
        f.write("\n\nDISTRIBUTION STATISTICS:\n")
        f.write("-" * 40 + "\n")
        
        if plot_data["sentence_lengths"]:
            f.write(f"Sentence Length (tokens) - Min: {min(plot_data['sentence_lengths'])}\n")
            f.write(f"Sentence Length (tokens) - Max: {max(plot_data['sentence_lengths'])}\n")
            f.write(f"Sentence Length (tokens) - 25th percentile: {np.percentile(plot_data['sentence_lengths'], 25):.1f}\n")
            f.write(f"Sentence Length (tokens) - 75th percentile: {np.percentile(plot_data['sentence_lengths'], 75):.1f}\n")
        
        if plot_data["tokens_per_word"]:
            f.write(f"\nTokens per Word - Min: {min(plot_data['tokens_per_word'])}\n")
            f.write(f"Tokens per Word - Max: {max(plot_data['tokens_per_word'])}\n")
            f.write(f"Tokens per Word - 25th percentile: {np.percentile(plot_data['tokens_per_word'], 25):.2f}\n")
            f.write(f"Tokens per Word - 75th percentile: {np.percentile(plot_data['tokens_per_word'], 75):.2f}\n")
        
        # Top frequent words
        f.write("\n\nTOP 50 MOST FREQUENT WORDS:\n")
        f.write("-" * 40 + "\n")
        for i, (word, freq) in enumerate(plot_data["word_freq"].most_common(50), 1):
            f.write(f"{i:2d}. {word:<20} : {freq:,}\n")
        
        # Top frequent characters
        f.write("\n\nTOP 30 MOST FREQUENT CHARACTERS:\n")
        f.write("-" * 40 + "\n")
        for i, (char, freq) in enumerate(plot_data["char_freq"].most_common(30), 1):
            char_repr = repr(char) if char in '\n\t\r ' else char
            f.write(f"{i:2d}. {char_repr:<10} : {freq:,}\n")
        
        # Character type breakdown
        f.write("\n\nCHARACTER TYPE BREAKDOWN:\n")
        f.write("-" * 40 + "\n")
        char_types = {'Letters': 0, 'Digits': 0, 'Whitespace': 0, 'Punctuation': 0}
        for char, freq in plot_data["char_freq"].items():
            if char.isalpha():
                char_types['Letters'] += freq
            elif char.isdigit():
                char_types['Digits'] += freq
            elif char.isspace():
                char_types['Whitespace'] += freq
            else:
                char_types['Punctuation'] += freq
        
        total_chars = sum(char_types.values())
        for char_type, count in char_types.items():
            percentage = (count / total_chars * 100) if total_chars > 0 else 0
            f.write(f"{char_type:<15}: {count:,} ({percentage:.2f}%)\n")
    
    logger.info(f"Statistics saved to {stats_file}")

def main():
    base_dir = Path("..")
    output_dir = Path("data_viz")
    
    datasets = {
        "English": base_dir / "datasets" / "english_datasets" / "deduplicated.txt",
        "Telugu":  base_dir / "datasets" / "telugu_datasets" / "deduplicated.txt",
        "Nepali":  base_dir / "datasets" / "nepali_datasets" / "deduplicated.txt",
    }
    tokenizer_path = base_dir / "tokenizer-suite" / "tokenizer_multilingual_bpe_v3" / "tokenizer.json"
    
    if not tokenizer_path.exists():
        logger.error(f"Tokenizer file not found: {tokenizer_path}")
        return
        
    logger.info(f"Loading tokenizer from {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    # Store all results for comparison
    all_stats = {}
    all_plot_data = {}

    for dataset_name, dataset_path in datasets.items():
        logger.info(f"Processing {dataset_name} dataset: {dataset_path}")
        result = compute_stats(tokenizer, dataset_path)
        if result:
            stats, plot_data = result
            all_stats[dataset_name] = stats
            all_plot_data[dataset_name] = plot_data
            print_stats(dataset_name, stats)
            
            # Save statistics to text file
            logger.info(f"Saving statistics to file for {dataset_name}")
            save_stats_to_file(dataset_name, stats, plot_data, output_dir)
            
            # Create visualizations for each dataset
            logger.info(f"Creating visualizations for {dataset_name}")
            create_visualizations(dataset_name, stats, plot_data, output_dir)
    
    # Create comparison plots
    if len(all_stats) > 1:
        logger.info("Creating comparison visualizations")
        create_comparison_plots(all_stats, output_dir)
        
        # Save comprehensive summary
        logger.info("Saving comprehensive summary")
        save_comprehensive_summary(all_stats, output_dir)

def create_comparison_plots(all_stats: dict, output_dir: Path):
    """Create comparison plots across all datasets."""
    plt.figure(figsize=(15, 10))
    
    # Metrics to compare
    metrics = [
        "Total Tokens", "Total Words", "Total Sentences", "Vocabulary Size",
        "Mean Sentence Length (tokens)", "Mean Tokens per Word", 
        "Mean Word Length (chars)", "Unique Tokens"
    ]
    
    datasets = list(all_stats.keys())
    
    # Create comparison bar plots
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('Dataset Comparison Across Languages', fontsize=16, fontweight='bold')
    
    for i, metric in enumerate(metrics):
        ax = axes[i // 4, i % 4]
        values = [all_stats[dataset][metric] for dataset in datasets]
        colors = plt.cm.Set3(np.linspace(0, 1, len(datasets)))
        
        bars = ax.bar(datasets, values, color=colors)
        ax.set_title(metric)
        ax.set_ylabel('Value')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            if isinstance(value, float):
                label = f'{value:.2f}'
            else:
                label = f'{value:,}'
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   label, ha='center', va='bottom', fontsize=8)
        
        # Rotate x-axis labels if needed
        if len(max(datasets, key=len)) > 8:
            ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'dataset_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create a summary table
    plt.figure(figsize=(12, 8))
    plt.axis('off')
    
    # Prepare data for table
    table_data = []
    for metric in metrics:
        row = [metric]
        for dataset in datasets:
            value = all_stats[dataset][metric]
            if isinstance(value, float):
                row.append(f'{value:.2f}')
            else:
                row.append(f'{value:,}')
        table_data.append(row)
    
    # Create table
    table = plt.table(cellText=table_data,
                     colLabels=['Metric'] + datasets,
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.3] + [0.2] * len(datasets))
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Color code the header
    for i in range(len(datasets) + 1):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    plt.title('Comprehensive Dataset Statistics Comparison', 
              fontsize=14, fontweight='bold', pad=20)
    
    plt.savefig(output_dir / 'statistics_table.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"All visualizations saved to {output_dir}")

def save_comprehensive_summary(all_stats: dict, output_dir: Path):
    """Save a comprehensive summary comparing all datasets."""
    summary_file = output_dir / "comprehensive_summary.txt"
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("COMPREHENSIVE MULTILINGUAL DATASET ANALYSIS SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        
        # Dataset overview
        f.write("DATASET OVERVIEW:\n")
        f.write("-" * 40 + "\n")
        for dataset_name, stats in all_stats.items():
            f.write(f"{dataset_name}:\n")
            f.write(f"  Total Sentences: {stats['Total Sentences']:,}\n")
            f.write(f"  Total Words: {stats['Total Words']:,}\n")
            f.write(f"  Total Tokens: {stats['Total Tokens']:,}\n")
            f.write(f"  Vocabulary Size: {stats['Vocabulary Size']:,}\n")
            f.write("\n")
        
        # Comparison metrics
        f.write("\nCOMPARISON METRICS:\n")
        f.write("-" * 40 + "\n")
        
        metrics = [
            "Total Tokens", "Total Words", "Total Sentences", "Vocabulary Size",
            "Mean Sentence Length (tokens)", "Mean Tokens per Word", 
            "Mean Word Length (chars)", "Unique Tokens"
        ]
        
        # Create comparison table
        f.write(f"{'Metric':<30}")
        for dataset in all_stats.keys():
            f.write(f"{dataset:>15}")
        f.write("\n" + "-" * (30 + 15 * len(all_stats)) + "\n")
        
        for metric in metrics:
            f.write(f"{metric:<30}")
            for dataset_name in all_stats.keys():
                value = all_stats[dataset_name][metric]
                if isinstance(value, float):
                    f.write(f"{value:>15.2f}")
                else:
                    f.write(f"{value:>15,}")
            f.write("\n")
        
        # Key insights
        f.write("\n\nKEY INSIGHTS:\n")
        f.write("-" * 40 + "\n")
        
        # Find dataset with most tokens
        max_tokens_dataset = max(all_stats.keys(), key=lambda x: all_stats[x]['Total Tokens'])
        min_tokens_dataset = min(all_stats.keys(), key=lambda x: all_stats[x]['Total Tokens'])
        f.write(f"• Largest dataset by tokens: {max_tokens_dataset} ({all_stats[max_tokens_dataset]['Total Tokens']:,} tokens)\n")
        f.write(f"• Smallest dataset by tokens: {min_tokens_dataset} ({all_stats[min_tokens_dataset]['Total Tokens']:,} tokens)\n")
        
        # Find dataset with highest vocabulary
        max_vocab_dataset = max(all_stats.keys(), key=lambda x: all_stats[x]['Vocabulary Size'])
        min_vocab_dataset = min(all_stats.keys(), key=lambda x: all_stats[x]['Vocabulary Size'])
        f.write(f"• Richest vocabulary: {max_vocab_dataset} ({all_stats[max_vocab_dataset]['Vocabulary Size']:,} unique words)\n")
        f.write(f"• Smallest vocabulary: {min_vocab_dataset} ({all_stats[min_vocab_dataset]['Vocabulary Size']:,} unique words)\n")
        
        # Tokenization efficiency
        f.write("\n• Tokenization Efficiency (tokens per word):\n")
        for dataset_name in sorted(all_stats.keys(), key=lambda x: all_stats[x]['Mean Tokens per Word']):
            ratio = all_stats[dataset_name]['Mean Tokens per Word']
            f.write(f"  {dataset_name}: {ratio:.3f} tokens/word\n")
        
        # Sentence complexity
        f.write("\n• Average Sentence Complexity (tokens per sentence):\n")
        for dataset_name in sorted(all_stats.keys(), key=lambda x: all_stats[x]['Mean Sentence Length (tokens)'], reverse=True):
            length = all_stats[dataset_name]['Mean Sentence Length (tokens)']
            f.write(f"  {dataset_name}: {length:.1f} tokens/sentence\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("Analysis completed successfully!\n")
        f.write(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    logger.info(f"Comprehensive summary saved to {summary_file}")

if __name__ == "__main__":
    main()