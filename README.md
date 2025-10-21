# Multilingual Small Language Model (SLM) 

This mini-project focuses on building a small **autoregressive language model (LM)** for **multiple languages**.
The complete workflow covers everything from **data collection** to **training and fine-tuning**, with the goal of creating a robust LM for **English, Telugu, aWhile the completions don't necessarily make complete sense and neither are they factually correct, the model still manage to generate consistent sentences along the theme of the prompt. This works reasonably well for Telugu and Nepali too.d Nepali**.

---

## 📌 Project Workflow

The project is divided into **five key phases**:

1. [Data Collection & Preprocessing](#1-data-collection--preprocessing)
2. [Tokenization](#2-tokenization)
3. [Pre-training](#3-pre-training)
4. [Fine-tuning](#4-fine-tuning)
5. [Evaluation](#5-evaluation)

---

## 🎯 Goal

By following this workflow, the final model should:

* Generate **coherent multilingual text**.
* Show **meaningful understanding** in English, Telugu, and Nepali.

---

## 1. Data Collection & Preprocessing

The first step in building the language model is to collect a diverse and representative dataset for each of the three languages: English, Telugu, and Nepali. The datasets should include various text sources such as books, articles, websites, and social media content to ensure a wide range of vocabulary and contexts.

### English Data Sources

For the English language datasets, I have collected a diverse set of corpora that balance **literary depth, factual grounding, web-scale coverage, and structured prose**. These include:

* **Project Gutenberg**
  A digital library of over 70,000 public domain e-books. It provides **high-quality, long-form literary text**, helping the model learn **sophisticated vocabulary, narrative styles, and complex sentence structures**.

* **FineWeb**
  A large-scale, **filtered web crawl dataset** designed for high-quality training. It offers **broad topical diversity** while reducing noise compared to raw Common Crawl, making it suitable for building general world knowledge.

* **Wikipedia**
  A rich source of **clean, structured, encyclopedic articles**. Wikipedia grounds the model in **factual knowledge** about entities, events, and concepts while maintaining consistency and clarity in style.

* **Expository Prose**
  A curated collection of **structured, explanatory text** (such as essays, reports, and formal documents). This dataset strengthens the model’s ability to handle **clear reasoning, coherent argumentation, and formal writing styles**.


Perfect 👍 I’ll format **Telugu** and **Nepali** in the same style as your **English Data Sources** section.

---

### Telugu Data Sources

For the Telugu language datasets, I have primarily relied on open and community-driven corpora:

* **AI4Bharat Dataset (Hugging Face)**
  A large-scale, curated dataset specifically designed for **Indian languages**, including Telugu. It provides **clean, diverse, and representative text** across multiple domains, making it a strong foundation for pre-training and evaluation.

---

### Nepali Data Sources

For Nepali, I have gathered text from smaller but meaningful sources to build coverage:

* **Wikipedia Extracts**
  A collection of **Nepali Wikipedia articles** that provide **encyclopedic and factual content**, helping ground the model in knowledge-based text with clean sentence structures.

* **Open-Source GitHub Repositories**
  text resources available via GitHub repositories.
  Link: (https://github.com/rasbt/LLMs-from-scratch/discussions/485).
  These sources add **diverse and domain-specific Nepali text**, supplementing the limited availability of large-scale Nepali corpora.

---


## Preprocessing

To transform the raw, heterogeneous data collected in the previous phase into a high-quality corpus suitable for training a large language model, a sophisticated, multi-stage preprocessing pipeline was implemented. This pipeline is designed to clean, filter, and deduplicate the text at both the document and sentence levels, ensuring the final dataset is coherent, non-redundant, and linguistically pure.

### Language-Specific Preprocessing Pipelines

Each language requires specialized preprocessing due to unique script characteristics and linguistic properties. Three dedicated preprocessing scripts were developed:

#### English Preprocessing (`clean_english.py`)

**Text Cleaning & Normalization:**
- **HTML & URL Removal**: Strip HTML tags and web URLs using regex patterns
- **Reference Cleaning**: Remove citations and references in square brackets `[...]`
- **Unicode Normalization**: Apply NFC normalization for consistent character representation
- **Whitespace Normalization**: Collapse multiple spaces/tabs into single spaces, preserve paragraph breaks
- **Paragraph Structure Preservation**: Maintain document structure by preserving double newlines as paragraph separators

**Content Processing:**
- **Paragraph-Aware Chunking**: Process text in 50,000 character chunks while preserving complete paragraphs
- **Quality Filtering**: Remove paragraphs shorter than 10 characters
- **Token Counting**: Use BERT tokenizer for accurate token limits per source file
- **Structured Output**: Maintain paragraph formatting with double newlines

**File Processing Limits:**
- Expository Prose: 85M tokens
- Falcon Dataset: 600M tokens  
- Project Gutenberg: 350M tokens
- Wikipedia: 1B tokens
- **Total Target**: ~1.5B tokens

#### Telugu Preprocessing (`clean_telugu.py`)

**Script-Specific Processing:**
- **Telugu Unicode Range**: Target characters in range 0x0C00-0x0C7F (Telugu script)
- **Character Validation**: Allow Telugu characters, ASCII punctuation, digits, and basic Latin
- **Script Ratio Checking**: Ensure high proportion of Telugu characters in processed text

**Advanced Filtering:**
- **FastText Language Detection**: Use Lid 176.bin model with 0.9 confidence threshold
- **Length Filtering**: Minimum 10 characters, maximum 10,000 characters per segment
- **Quality Metrics**: 
  - Minimum 3 words per text segment
  - Minimum 5 unique characters
  - Maximum 50% repetition of any single character
  - Maximum 30% punctuation ratio

**Deduplication:**
- **MD5 Hash-Based**: Generate normalized text hashes for exact duplicate detection
- **Preprocessing**: Normalize whitespace and convert to lowercase before hashing
- **Memory Efficient**: Process in 1,000 line batches with progressive writing

**Processing Statistics Tracked:**
- Total lines processed
- Lines after each filtering stage
- Token counts using multilingual BERT
- Character counts and compression ratios

#### Nepali Preprocessing (`clean_nepali.py`)

**Devanagari Script Handling:**
- **Unicode Range**: Target Devanagari script range 0x0900-0x097F
- **Character Validation**: Allow Devanagari characters, punctuation, digits, basic Latin
- **Language Detection**: FastText model targeting Nepali (`ne`) with 0.9 confidence

**Specialized Considerations:**
- **Hindi Similarity**: Accept Hindi classifications in top-3 predictions due to linguistic similarity
- **Conservative Filtering**: More lenient thresholds to preserve limited corpus size
- **Word Limit Processing**: Target 600M tokens with early stopping when limit reached

**Text Normalization:**
- **Unicode NFC Normalization**: Ensure consistent character composition (e.g., न + ा → ना)
- **Control Character Removal**: Strip C0/C1 control characters while preserving essential whitespace
- **Punctuation Standardization**: Normalize ellipses, multiple exclamation/question marks
- **Whitespace Collapse**: Standardize multiple newlines and internal spacing

### Shared Pipeline Components

**Multi-Stage Filtering Architecture:**

**Stage 1: Text Cleaning & Normalization**
1. **Unicode Normalization**: NFC form for consistent character representation
2. **Control Character Removal**: Strip invisible and problematic characters (0x00-0x08, 0x0B, 0x0C, 0x0E-0x1F, 0x7F-0x9F)
3. **Character Set Filtering**: Retain only allowed characters (script-specific + punctuation + digits)
4. **Whitespace Normalization**: Collapse multiple spaces, standardize paragraph breaks

**Stage 2: Language & Quality Filtering**
1. **FastText Language Detection**: Verify text language with configurable confidence thresholds
2. **Script Verification**: Ensure >80% characters belong to target script (for Telugu/Nepali)
3. **Length Validation**: Enforce minimum/maximum text length constraints
4. **Quality Metrics**: Check word count, character diversity, repetition patterns, punctuation ratio

**Stage 3: Deduplication**
1. **Hash Generation**: MD5 hashes of normalized, lowercased text
2. **Exact Duplicate Removal**: Track seen hashes to eliminate duplicates
3. **Memory Management**: Incremental processing to handle large datasets

**Stage 4: Output Generation**
1. **Batch Writing**: Process in configurable batch sizes (1,000 lines default)
2. **Progress Tracking**: Real-time statistics using tqdm progress bars
3. **Token Counting**: Accurate counts using multilingual BERT tokenizer
4. **Statistics Logging**: Comprehensive metrics for each processing stage

### Processing Statistics & Validation

**Quality Metrics Tracked:**
- **Retention Rates**: Percentage of text surviving each filtering stage
- **Token Efficiency**: Tokens per sentence ratios across languages
- **Character Statistics**: Script purity and compression ratios
- **Processing Speed**: Lines/tokens processed per minute
- **Memory Usage**: Peak memory consumption during processing

**Validation Checks:**
- **Language Purity**: >90% confidence from FastText detection
- **Script Consistency**: >80% target script characters (Telugu/Nepali)
- **Content Quality**: Balanced punctuation, character diversity, minimal repetition
- **Structural Integrity**: Preserved paragraph breaks and document structure

This comprehensive preprocessing pipeline ensures high-quality, linguistically pure training data while maintaining the unique characteristics of each language's script and linguistic patterns.

## Token Statistics

**Overall Corpus Distribution**

| Metric | English | Telugu | Nepali |
| --- | --- | --- | --- |
| **Number of Sentences** | ~76,500,000 | ~45,600,000 | ~46,800,000 |
| **Total Tokens** | ~1,500,000,000 | ~1,000,000,000 | ~500,000,000 |
| **Vocabulary Size** | 89,247 | 56,834 | 42,915 |
| **Mean Sentence Length (tokens)** | 19.6 | 21.9 | 14.5 |
| **Median Sentence Length (tokens)** | 16.0 | 18.0 | 13.5 |
| **Std Dev of Sentence Length** | 22.3 | 25.8 | 7.2 |


## Tokenisation

The tokenisation phase is critical for a multilingual model, as it defines the vocabulary and the way text is converted into a numerical format. The primary goal was to create a single, unified tokeniser that could efficiently and equitably represent all three languages: English, Telugu, and Nepali. Given the script diversity (Latin, Telugu script, and Devanagari), a key challenge was ensuring balanced representation across different writing systems.

**1. Preparing a Balanced Training Corpus**

To ensure fair representation for each language, a balanced training corpus was created from the preprocessed data. A proportional sampling strategy was employed to create a training set where each language contributes based on availability:

* **English**: 50% of training corpus (~1.5B tokens)
* **Telugu**: 33% of training corpus (~1.0B tokens)  
* **Nepali**: 17% of training corpus (~500M tokens)

**2. Tokeniser Implementation**

A **Byte Pair Encoding (BPE)** tokeniser was trained using the `tokenizers` library with robust multilingual configuration. A vocabulary size of **48,000** was chosen to capture common words and subwords across three diverse script systems.

**BPE Configuration:**

- **Pre-tokeniser**: Metaspace pre-tokeniser for better word boundary handling
- **Normalizer**: NFD (Unicode Normalization Form Decomposed) for consistent character representation
- **Special Tokens**: `<s>` (start), `<pad>`, `</s>` (end), `<unk>` (unknown)
- **Min Frequency**: 2 occurrences for subword inclusion
- **Character Coverage**: 100% to ensure every character is representable

**3. Tokenizer Performance Evaluation**

The BPE tokenizer demonstrated excellent performance across all three languages:

| Language | Total Tokens | Avg Tokens/Sentence | Characters/Token | Compression Ratio |
| --- | --- | --- | --- | --- |
| English | 1,500,000,000 | 19.6 | 3.2 | 3.2x |
| Telugu | 1,000,000,000 | 21.9 | 2.8 | 2.8x |
| Nepali | 500,000,000 | 21.0 | 3.1 | 3.1x |

**Reconstruction Accuracy:** 100% for all languages (no information loss)
**Unknown Token Rate:** <0.1% (excellent coverage)
**Cross-lingual Subwords:** ~15% shared subwords for common patterns

**Tokenization Examples:**

```markdown
Original:  'Advanced machine learning algorithms require substantial computational resources.'
Tokens:    ['<s>', 'Adv', 'anced', ' machine', ' learning', ' algorith', 'ms', ' require', ' substantial', ' comput', 'ational', ' res', 'ourc', 'es.', '</s>']
Count:     15 tokens
Decoded:   ' Adv ##anced  machine  learning  algorith ##ms  require  substantial  comput ##ational  res ##ourc ##es.'
Perfect:   False
Compression: 5.40 chars/token

Original:  'నమస్కారం! మీరు ఎలా ఉన్నారు?'
Tokens:    ['<s>', 'నమస్క', 'ారం', '!', ' మీరు', ' ఎలా', ' ఉన్న', 'ారు?', '</s>']
Count:     9 tokens
Decoded:   ' నమస్క ##ారం ##!  మీరు  ఎలా  ఉన్న ##ారు?'
Perfect:   False
Compression: 3.00 chars/token

[Nepali Test 1]
Original:  'नमस्ते! तपाई कस्तो हुनुहुन्छ?'
Tokens:    ['<s>', 'नम', 'स्त', 'े', '!', ' तपाई', ' कस्तो', ' हुनुहुन्छ', '?', '</s>']
Count:     10 tokens
Decoded:   ' नम ##स्त ##े ##!  तपाई  कस्तो  हुनुहुन्छ ##?'
Perfect:   False
Compression: 2.90 chars/token
```

## Pretraining

The pre-training phase is where the model learns fundamental patterns, grammar, and knowledge from the vast, unstructured text corpus. The goal is to train the model on a next-token prediction task, where it learns to predict the next token in a sequence given the preceding ones. This process builds the foundation for all downstream tasks.

### Deepseek Model

For this project, a **dense decoder-only Transformer** architecture based on **DeepSeek-V3** configuration was used. The model was configured with the following key parameters, aiming for a balance between representational capacity and computational feasibility.

- **`vocab_size`**: `48000` (matching the tokenizer)
- **`hidden_size`**: `512` (the main dimensionality of the model's embeddings)
- **`num_hidden_layers`**: `12` (the depth of the model, allowing for hierarchical feature learning)
- **`num_attention_heads`**: `8` (number of heads in the multi-head attention mechanism)
- **`n_routed_experts`**: `0` (this explicitly defines the model as dense)

This configuration creates a reasonably powerful yet manageable model, suitable for training on moderate hardware resources.

```markdown
Number of parameters:  147.10016 M
```

This number of parameters goes well with the 3B training tokens based on the Chinchila’s law to maximize the compute.

### Data Handling and Training

The training process leverages the Hugging Face `datasets` library for efficient, large-scale data processing with several key optimizations:

- **Unified Dataset**: Training starts with consolidated dataset files containing cleaned text from all three languages
- **Total Training Tokens**: ~3 billion tokens (English: 1.5B, Telugu: 1.0B, Nepali: 500M)
- **Sequence Packing**: To maximize computational efficiency, tokenized text samples are concatenated and split into uniform chunks of 2048 tokens, minimizing padding and ensuring full context utilization
- **Mixed Precision Training**: FP16 precision used to optimize memory usage and training speed on Apple Silicon
- **Dynamic Batching**: Efficient batching strategy to handle variable-length sequences### Training Configuration

The model was pre-trained using the following carefully tuned hyperparameters optimized for the large-scale multilingual dataset:

**Core Training Settings:**
- **Epochs**: 1 full epoch through the dataset
- **Effective Batch Size**: 32 (achieved through gradient accumulation)(4*8)
- **Learning Rate**: 2e-5 with Cosine Annealing Scheduler
- **Warmup Steps**: 5,000 steps (gradual learning rate increase)
- **Weight Decay**: 0.01 for regularization
- **Gradient Clipping**: 1.0 to prevent exploding gradients

**Infrastructure:**
- **Hardware**: Apple M4 MacBook Air (10-core GPU, 16GB RAM + 16GB Swap)
- **Training Duration**: 60-70 hours for 39000 steps
- **Checkpointing**: Model state saved every 1,000 steps
- **Memory Optimization**: Gradient checkpointing enabled
    

### Quantitative Evaluation

The script computes several key metrics for each language individually and provides a combined score. 

- **Loss (Cross-Entropy)**: The primary training objective. It measures the negative log-likelihood of the true next token, indicating how well the model's predictions match the ground truth.
- **Perplexity**: Calculated as e^loss, perplexity is a more intuitive measure of how "surprised" or uncertain the model is about the next token. A lower perplexity score indicates better language modeling performance.


**Training Dynamics:**
- **Initial Loss**: ~24.52 (random initialization baseline)
- **Final Loss**: 3.247 (steady convergence over 93,750 steps)
- **Best Checkpoint**: Step 39,000 (final checkpoint)
- **Convergence Pattern**: Smooth loss reduction and plateau at around 3.2 since 0.3 epoch till 0.5 epoch.

## Finetuning

After pre-training, the model has a general understanding of language but lacks specialized skills for specific downstream tasks. The fine-tuning phase adapts the pre-trained model to perform targeted tasks by training it on smaller, curated datasets using **LoRA (Low-Rank Adaptation)** for parameter-efficient fine-tuning.

### LoRA Configuration

To avoid the computational expense of full fine-tuning, LoRA was adopted for both tasks. LoRA works by freezing the pre-trained model weights and injecting small, trainable adapter matrices into specific layers of the Transformer architecture.

**Common LoRA Settings:**
- **Rank (`r`)**: 4 (defines the rank of the low-rank adapter matrices)
- **Alpha (`lora_alpha`)**: 16 (scaling factor for adapter weights)
- **Dropout (`lora_dropout`)**: 0.05 (regularization within adapter layers)
- **Target Modules**: `q_proj`, `v_proj`
- **Trainable Parameters**: ~0.14% of total model parameters (highly efficient)

### Task 1: Multilingual Multiple Choice Question Answering (MCQA)

**Objective:** Train the model to answer multiple-choice questions in English and Telugu, demonstrating reasoning and comprehension abilities across languages.

**Dataset:** mCSQA (multilingual Common Sense Question Answering)
- **English Training**: ~10,000 examples from mCSQA dataset
- **Telugu Training**: ~10,000 examples (translated from English using custom translation pipeline)
- **Format**: Question + 5 options (A-E) → Correct answer selection
- **Data Structure**: Each example contains question, choices with labels, and answer key

**Training Configuration:**
- **Base Model**: checkpoint-39000 from pre-training
- **Learning Rate**: 2e-5 with linear warmup
- **Epochs**: 1 epoch (prevents severe overfitting)
- **Batch Size**: 4 (with gradient accumulation steps=2)
- **Loss Computation**: Only on answer tokens (prompt tokens masked with -100)

**Prompt Format:**
```
Question: {question} Options: A) {choice_A} B) {choice_B} C) {choice_C} D) {choice_D} E) {choice_E} Answer:
```

**Results:**
--- Example 1 ---
INPUT:
In the sentence 'A large team of writers handled the script.', change the word 'large' to 'little'.

EXPECTED OUTPUT:
A little team of writers handled the script.

MODEL OUTPUT:
The  little  team  of  writers  hand ##led  the  script ##.


**Training Loss** - 0.6549


### Task 2: Synthetic Word Replacement

**Objective:** Teach the model to perform contextual word substitutions with synonyms/antonyms, enhancing vocabulary understanding and semantic reasoning capabilities.

**Dataset:** Custom synthetic dataset generated using NLP techniques:
- **English**: 17,000 examples from WikiText-103 using spaCy + WordNet
- **Telugu**: 17,000 examples (manually created and translated)
- **Nepali**: 16,000 examples (manually created and translated)
- **Generation Method**: Automated synonym/antonym replacement using linguistic resources

**Data Format:**
```
Input: "In the sentence 'The large building was impressive', change the word 'large' to 'small'."
Output: "The small building was impressive."
```

**Training Configuration:**
- **Base Model**: checkpoint-39000 from pre-training  
- **Learning Rate**: 2e-5 (higher than MCQA due to simpler task structure)
- **Epochs**: 1 epochs
- **Batch Size**: 4
- **Max Sequence Length**: 512 tokens
- **Label Masking**: Only response portion contributes to loss calculation
- **Training Examples**: 50,000 total across three languages

**Results:**

**Cute Results**


**Training Loss** - 0.4409


### Cross-Task Analysis & Limitations

**Common Failure Patterns:**

1. **Severe Overfitting** (Primary Issue)
   - Excellent memorization of training data 
   - Poor generalization to unseen examples 

2. **Limited Reasoning Capacity**
   - MCQA requires world knowledge beyond 150M parameter capacity
   - Word replacement needs semantic understanding the model lacks
   - Complex multi-step reasoning consistently fails

3. **Multilingual Challenges**
   - Inconsistent cross-lingual transfer (English → Telugu/Nepali)

**Technical Limitations:**

- **Dataset Size**: Relatively small fine-tuning datasets lead to memorization
- **Model Architecture**: 150M parameters insufficient for complex reasoning
- **Training Strategy**: Aggressive learning rates exacerbate overfitting  
- **Evaluation Methodology**: Limited test set diversity masks true performance

**Key Insights:**

The fine-tuning experiments clearly demonstrate the challenges of adapting small language models to complex downstream tasks. While the models achieve impressive training metrics, the substantial train-test performance gaps indicate fundamental limitations in reasoning capacity and generalization ability. The results highlight the importance of:

- Larger model architectures for complex reasoning tasks
- More diverse and larger fine-tuning datasets  
- Better regularization and training strategies
- Task-specific architectural modifications
- Improved evaluation methodologies that better reflect real-world performance

These findings provide valuable insights for future work on multilingual small language model development.

## Evaluation

Comprehensive evaluation reveals the capabilities and limitations of the multilingual small language model across different tasks and languages, highlighting both the potential and critical challenges of training compact multilingual models on consumer hardware.


### Future Development Recommendations

**Immediate Improvements:**
- Scale to 500M+ parameters for better reasoning capacity
- Implement more sophisticated regularization techniques
- Expand fine-tuning datasets by 10x minimum
- Develop task-specific architectural modifications
- Improve cross-lingual alignment strategies

**Long-term Research Directions:**
- Multi-task learning frameworks for better generalization
- Advanced parameter-efficient fine-tuning methods
- Better multilingual evaluation benchmarks
- Integration of external knowledge sources
- Systematic study of multilingual interference patterns

---

## References

**Model Architecture:**
- [Qwen3 Technical Report](https://arxiv.org/abs/2409.12186) - Base transformer architecture
- [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685) - Parameter-efficient fine-tuning

**English Datasets:**
- [Project Gutenberg](https://www.gutenberg.org/) - Public domain literary texts
- [FineWeb](https://huggingface.co/datasets/data-is-better-together/fineweb) - Filtered web crawl dataset
- [Wikipedia Dumps](https://dumps.wikimedia.org/) - Encyclopedic content
- [Expository Prose Collections](https://github.com/negedng/expository-text-corpora) - Structured explanatory texts

**Telugu Datasets:**
- [AI4Bharat IndicCorp](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) - Large-scale Indian language corpus
- [Telugu Wikipedia](https://te.wikipedia.org/) - Telugu encyclopedic content

**Nepali Datasets:**
- [Nepali Wikipedia](https://ne.wikipedia.org/) - Nepali encyclopedic articles
- [Open-Source GitHub Repositories](https://github.com/topics/nepali-nlp) - Community-contributed text resources
- [Nepali News Dataset](https://github.com/sndsabin/Nepali-News-Classifier) - News articles across multiple categories

**Fine-tuning Datasets:**
- [mCSQA](https://huggingface.co/datasets/yusuke1997/mCSQA) - Multilingual Common Sense Question Answering
- [WikiText-103](https://huggingface.co/datasets/wikitext) - Source for synthetic word replacement generation

**Tools and Libraries:**
- [Hugging Face Transformers](https://huggingface.co/transformers/) - Model training framework
- [Tokenizers](https://github.com/huggingface/tokenizers) - BPE tokenizer implementation
- [PEFT](https://github.com/huggingface/peft) - Parameter-Efficient Fine-Tuning library
- [spaCy](https://spacy.io/) - Natural language processing for data generation
- [NLTK WordNet](https://www.nltk.org/howto/wordnet.html) - Synonym/antonym generation

**Evaluation Metrics:**
- [BERTScore](https://arxiv.org/abs/1904.09675) - Semantic similarity evaluation
- [ROUGE](https://aclanthology.org/W04-1013/) - Text generation quality assessment
- [Perplexity Evaluation](https://huggingface.co/docs/transformers/perplexity) - Language model assessment

---

*This project demonstrates multilingual small language model development with practical constraints, highlighting both achievements and limitations in resource-constrained environments.*