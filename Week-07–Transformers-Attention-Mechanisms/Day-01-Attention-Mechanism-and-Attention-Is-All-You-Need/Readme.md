Week 7 Day 1 - Attention Is All You Need (Transformer Implementation)
README.md
Assignment Overview
This assignment covers the fundamental concepts of the Transformer architecture with a focus on Attention mechanisms. The work includes understanding the evolution from Seq2Seq models to Transformers, implementing the Transformer from scratch in PyTorch, training on English-to-German translation, and analyzing attention patterns.

Part 1: Understanding the Transformer Architecture
Historical Context: Seq2Seq Models
What it is: Sequence-to-sequence models transform one sequence to another using an encoder-decoder architecture.

Basic Idea:

Encoder processes the input sequence and compresses it into a fixed-size context vector

Decoder takes this context vector and generates the output sequence

Used for tasks like machine translation, text summarization, and image captioning

Limitations:

The encoder squeezes all information into a single context vector

For long sentences, information from the beginning gets "forgotten"

No direct connection between decoder and earlier encoder states

The Attention Mechanism
What it is: Attention allows the decoder to look at ALL encoder outputs at each decoding step, not just a single context vector.

Key Insight:

At each step, the decoder asks: "Which input words are most relevant right now?"

The model assigns weights to each encoder output

Higher weights mean "pay more attention"

Benefits:

Preserves context throughout the translation

Direct connections between encoder and decoder

Better handling of long sentences

The Transformer Revolution (2017)
What it is: A class of deep learning models that uses Self-Attention instead of recurrence (RNNs/LSTMs).

Key Principles:

No recurrence - processes all words in parallel

Uses Self-Attention for representations

Achieves state-of-the-art performance across multiple tasks

Impact:

Foundation for BERT, GPT, Gemini, Llama, and all modern LLMs

De facto standard in NLP

Massive speed improvements on GPUs

Part 2: Understanding Attention Mechanisms
Scaled Dot-Product Attention
Formula:

text
Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V
Components:

Component	Purpose
Q (Query)	"What am I looking for?"
K (Key)	"What do I contain?"
V (Value)	"What is my actual meaning?"
√d_k	Scaling factor to prevent extremely small gradients
Steps:

Calculate alignment scores: scores = Q·K^T

Scale: scores = scores / √d_k

Apply softmax to get attention probabilities

Weighted sum: output = softmax(scores) · V

Multi-Head Attention
Formula:

text
MultiHead(Q, K, V) = Concat(head₁, ..., headₕ) · Wᴼ
where headᵢ = Attention(Q·Wᵢᴼ, K·Wᵢᴷ, V·Wᵢⱽ)
Why Multiple Heads:

Single Head	Multi-Head
One attention pattern	Multiple patterns simultaneously
Limited perspective	Rich representations
Head 1: Grammar patterns
Head 2: Positional relationships
Head 3: Semantic meaning
Process:

Linear projections for Q, K, V

Split into h heads

Scaled Dot-Product Attention per head

Concatenate all heads

Final linear projection

Positional Encoding
Why needed: Self-attention has no sense of order. Words are treated as a set, not a sequence.

Formula:

text
PE(pos, 2i)     = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1)   = cos(pos / 10000^(2i/d_model))
Properties:

Different frequencies → unique pattern for each position

PE(pos+k) can be represented as a linear function of PE(pos)

Enables learning relative positions

Part 3: Transformer Architecture Implementation
Encoder
Layer Structure:

text
Input
  ↓
Multi-Head Self-Attention  ← Q, K, V from same input
  ↓
Add & LayerNorm  ← Residual connection
  ↓
Feed-Forward Network
  ↓
Add & LayerNorm  ← Residual connection
  ↓
Output
Components:

Token Embedding: Maps words to vectors

Positional Encoding: Adds position information

6 Layers of Self-Attention + FFN

LayerNorm after each sub-layer

Decoder
Layer Structure:

text
Input
  ↓
Masked Self-Attention  ← Masked to prevent looking ahead
  ↓
Add & LayerNorm
  ↓
Encoder-Decoder Attention  ← Q from decoder, K,V from encoder
  ↓
Add & LayerNorm
  ↓
Feed-Forward Network
  ↓
Add & LayerNorm
  ↓
Output
Two Types of Masks:

Mask Type	Purpose
Padding Mask	Ignore padding tokens
Subsequent Mask	Prevent decoder from looking at future tokens
Part 4: Dataset and Preprocessing
Dataset: Multi30k
Details:

Aspect	Information
Source	English
Target	German
Training	29,000 examples
Validation	1,014 examples
Testing	1,000 examples
Source	Image captions
Processing:

Tokenization with Spacy (en_core_web_sm, de_core_news_sm)

Lowercase conversion

Vocabulary building (max_size=10,000, min_freq=2)

Special Tokens:

Token	Purpose
<pad>	Padding shorter sequences
<s>	Start of sequence
</s>	End of sequence
<unk>	Unknown words
Part 5: Implementation Details
Model Parameters
Parameter	Value	Description
d_model	512	Embedding dimension
n_layers	6	Number of layers
n_heads	8	Attention heads
d_ff	2048	Feed-forward dimension
Dropout	0.1	Dropout rate
Vocabulary	10,000	Max vocab size
Training Configuration
Parameter	Value	Description
Batch Size	64	Samples per batch
Epochs	10	Training iterations
Learning Rate	Noam Schedule	Warmup + decay
Warmup Steps	4,000	Initial LR ramp-up
Clip	1.0	Gradient clipping
Optimizer	Adam	betas=(0.9, 0.98)
Part 6: Results
Training Progress
Epoch	Train Perplexity	Valid Perplexity	BLEU4
0	140.66	30.48	0.10
1	21.27	13.03	0.18
2	11.32	9.03	0.21
3	8.06	7.60	0.23
4	6.75	7.20	0.24
5	6.37	7.14	0.24
Test Results
Test Perplexity: 6.99

Test BLEU4: 0.24

Inference Performance
Processing Speed: ~145ms per image

Preprocessing: 83.2ms

Inference: 26.9ms

Postprocessing: 35.1ms

Part 7: Practice Exercises
Exercise 1: Average Attention Across Heads
Objective: Combine all 8 attention heads into a single average attention map.

Key Steps:

Extract attention scores from decoder

Average across head dimension

Visualize as heatmap

Identify the most important source words

Skills Demonstrated:

Understanding multi-head attention mechanics

Tensor manipulation with numpy

Heatmap visualization

Exercise 2: Beam Search
Objective: Implement beam search decoding to improve translation quality.

Key Steps:

Keep K candidate sequences (beams)

Expand each beam at every step

Prune to keep only the best K beams

Select the highest probability sequence

Skills Demonstrated:

Advanced decoding strategies

Log probability calculations

Algorithm optimization

Exercise 3: Error Analysis
Objective: Systematically identify and categorize translation errors.

Error Categories:

Category	Description
Word Order	Words exist but in wrong order
Wrong Word	Incorrect word choice
Missing Word	Target words not in prediction
Extra Word	Prediction has extra words
Gender/Case	German-specific errors
Skills Demonstrated:

Model evaluation

Error identification

Pattern recognition

Exercise 4: Head Pattern Analysis
Objective: Identify what different attention heads learn.

Key Steps:

Extract attention for each head

Analyze patterns:

Diagonal patterns (word-by-word)

Focus on specific positions

Distributed attention

Skills Demonstrated:

Model interpretability

Pattern identification

Hypothesis testing

Exercise 5: Model Compression
Objective: Create smaller models and compare performance.

Model Configurations:

Model	d_model	Layers	Heads	d_ff	Parameters
Original	512	6	8	2048	55.2M
Medium	256	4	4	1024	14.5M
Small	128	3	2	512	3.4M
Skills Demonstrated:

Model size understanding

Performance vs accuracy trade-offs

Production deployment considerations

Part 8: Key Learnings
Attention Concepts
Dot-product attention mechanics

Multi-head attention benefits

Masking for decoder

Positional encoding

Transformer Architecture
Encoder-decoder structure

Residual connections

Layer normalization

Feed-forward networks

Training Concepts
Noam learning rate schedule

Gradient clipping

BLEU score evaluation

Perplexity as a metric

Decoding Strategies
Greedy decoding

Beam search

Temperature sampling

Setup Instructions
Prerequisites
bash
pip install torch torchtext spacy
pip install numpy pandas matplotlib seaborn
pip install tqdm
pip install datasets

python -m spacy download en_core_web_sm
python -m spacy download de_core_news_sm
Environment Setup
Google Colab with GPU runtime

Python 3.8+

12GB+ RAM recommended

Dataset
Multi30k English-German translation dataset

Automatic download via torchtext

Common Issues and Solutions
Issue	Solution
OSError on imports	Restart kernel, reinstall torchtext
Spacy model not found	Download en_core_web_sm, de_core_news_sm
CUDA out of memory	Reduce batch size
Slow training	Use GPU runtime
TypeError in tokenization	Convert list to string
References
Attention Is All You Need - Vaswani et al., 2017

https://arxiv.org/abs/1706.03762

The Illustrated Transformer - Jay Alammar

https://jalammar.github.io/illustrated-transformer/

The Annotated Transformer - Harvard NLP

https://nlp.seas.harvard.edu/2018/04/03/attention.html

PyTorch Seq2Seq Tutorial - Ben Trevett

https://github.com/bentrevett/pytorch-seq2seq

Multi30k Dataset -

https://github.com/multi30k/dataset

Spacy Documentation -

https://spacy.io/

Author
Jazib Faisal
PureLogics AI Bootcamp
Week 7 Day 1 - Attention Is All You Need