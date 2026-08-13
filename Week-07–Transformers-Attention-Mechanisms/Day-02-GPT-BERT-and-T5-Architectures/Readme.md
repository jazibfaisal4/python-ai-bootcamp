Week 7 Day 2 - GPT, BERT, and T5 Architectures
Assignment Overview
This assignment covers the fundamental concepts of modern transformer-based language models with a focus on three major architectures: GPT (Generative Pre-trained Transformer), BERT (Bidirectional Encoder Representations from Transformers), and T5 (Text-to-Text Transfer Transformer). The work includes understanding the architectural differences between these models, implementing them from scratch using PyTorch, and analyzing their behavior on real-world natural language processing tasks.

Part 1: Understanding Transformer Architectures
1.1 The Transformer Foundation
What it is: The Transformer architecture, introduced in the paper "Attention is All You Need" (Vaswani et al., 2017), revolutionized natural language processing by replacing recurrent neural networks with attention mechanisms.

Core Components:

Self-attention mechanism that weighs the importance of different words in a sequence

Multi-head attention allowing the model to focus on different aspects of the input

Positional encoding to preserve sequence order information

Feed-forward neural networks for feature transformation

Layer normalization and residual connections for stable training

Why it matters: Transformers enabled parallel processing of sequences, leading to significant improvements in training speed and model performance.

1.2 GPT Architecture (Decoder-only)
Core Philosophy: Predict the next word given the previous context. This autoregressive approach enables the model to generate coherent text by predicting one token at a time.

Architecture Details:

Type: Decoder-only model consisting of stacked transformer decoder blocks

Attention Type: Causal (unidirectional) self-attention

Training Objective: Causal Language Modeling (CLM) - predicting the next token based only on previous tokens

Key Innovation: Uses a lower triangular attention mask that prevents tokens from attending to future positions

How Causal Attention Works:
The model creates a mask where each token can only attend to itself and tokens that come before it. This is achieved using a lower triangular matrix where:

Position 0 can attend to: itself

Position 1 can attend to: positions 0 and 1

Position 2 can attend to: positions 0, 1, and 2

And so on...

Strengths:

Excellent at text generation tasks

Natural language understanding through next-token prediction

Strong zero-shot and few-shot learning capabilities

Can generate long, coherent sequences

Limitations:

Cannot see future context when making predictions

May not capture full bidirectional context for understanding tasks

Generation can be slow due to autoregressive nature

Best Use Cases:

Chatbots and conversational AI

Content generation and creative writing

Code generation

Text completion and summarization

1.3 BERT Architecture (Encoder-only)
Core Philosophy: Understand the full context by looking at both left and right context simultaneously. This bidirectional approach enables deep understanding of language semantics.

Architecture Details:

Type: Encoder-only model with stacked transformer encoder blocks

Attention Type: Bidirectional (full) self-attention

Training Objectives:

Masked Language Modeling (MLM): Predict masked tokens using bidirectional context

Next Sentence Prediction (NSP): Predict if two sentences are consecutive

How Bidirectional Attention Works:
Unlike GPT's causal mask, BERT allows each token to attend to every other token in the sequence:

Position 0 can attend to: all positions (0, 1, 2, 3, ...)

Position 1 can attend to: all positions (0, 1, 2, 3, ...)

Each position has full visibility of the entire sequence

Special Features:

Uses special tokens: [CLS] for classification tasks and [SEP] for sentence separation

Token type embeddings to distinguish between different sentences

Pre-norm architecture (LayerNorm before attention)

GELU activation function instead of ReLU

Strengths:

Superior understanding of context and semantics

Excellent performance on classification tasks

Strong at extracting information from text

Can handle complex language understanding tasks

Limitations:

Not designed for text generation

Cannot produce coherent long-form text

Training is computationally intensive

Best Use Cases:

Sentiment analysis

Named Entity Recognition (NER)

Question answering (extractive)

Text classification

Feature extraction for downstream tasks

1.4 T5 Architecture (Encoder-Decoder)
Core Philosophy: Every NLP problem can be framed as a text-to-text problem. This unified approach simplifies the application of the model to various tasks.

Architecture Details:

Type: Full transformer with both encoder and decoder components

Attention Type: Bidirectional in encoder, causal in decoder

Training Objective: Span Corruption (masks consecutive spans of text and predicts the missing spans)

Key Innovation: Shared embedding matrix between encoder and decoder

How It Works:
The encoder processes the input sequence bidirectionally, understanding the full context. The decoder then generates the output sequence autoregressively, attending to both the encoder outputs and previously generated tokens.

Special Features:

Relative position bias (positions encoded as relative offsets)

Cross-attention between decoder and encoder outputs

Text-to-text framework for all tasks

Strengths:

Extremely flexible - can handle any text-based task

Excellent at transformation tasks

Unified approach simplifies model selection

Good generalization capabilities

Limitations:

More computationally intensive than single-component models

May be overkill for simple classification tasks

Larger model size due to both encoder and decoder

Best Use Cases:

Machine translation

Text summarization

Paraphrasing

Text-to-text transformations

Tasks requiring input-output mapping

1.5 Architecture Comparison
Feature	GPT	BERT	T5
Architecture Type	Decoder-only	Encoder-only	Encoder-Decoder
Attention Type	Causal (unidirectional)	Bidirectional	Bidirectional + Causal
Training Objective	Next-token prediction	MLM + NSP	Text-to-Text
Primary Strength	Generation	Understanding	Transformation
Parameter Count (small)	~124M	~110M	~60M
Best Suited For	Generation tasks	Classification, NER, QA	Translation, Summarization
Can Generate Text?	Yes	No	Yes
Sees Full Context?	No	Yes	Yes (encoder)
Part 2: Implementation Details
2.1 GPT Implementation
Core Components:

GPTSelfAttention Class:
This class implements the multi-head self-attention mechanism with causal masking:

Linear projections create Query, Key, and Value matrices

Input is reshaped for multi-head attention (batch, sequence length, embedding dimension -> batch, num_heads, sequence length, head_dimension)

Attention scores are computed using scaled dot-product attention

A causal mask is applied using a lower triangular matrix

Softmax is applied to get attention weights

The weights are multiplied with values to get the attention output

The output is reshaped and projected back to the original dimension

GPTBlock Class:
Each transformer block consists of:

Layer normalization followed by self-attention

Residual connection (adding input to attention output)

Layer normalization followed by feed-forward network

Residual connection (adding attention output to FFN output)

SimpleGPT Class:
The complete model includes:

Token embeddings (maps token IDs to vectors)

Position embeddings (encodes position information)

Dropout layer for regularization

Stack of transformer blocks

Final layer normalization

2.2 BERT Implementation
Core Components:

BertSelfAttention Class:
Similar to GPT but without causal masking:

Linear projections for Q, K, V

Multi-head attention split

Scaled dot-product attention (without causal mask)

Softmax and attention application

Output projection

BertLayer Class:
Features include:

Self-attention with pre-norm (LayerNorm before attention)

Residual connection with addition

GELU activation in feed-forward network

Pre-norm before FFN

Additional residual connections

SimpleBERT Class:
Includes additional features:

Token type embeddings (for sentence pair tasks)

Position embeddings

Token embeddings

Layer normalization on combined embeddings

Stack of encoder layers

2.3 T5 Implementation
Core Components:

T5SelfAttention Class:
Supports both self-attention and cross-attention:

Separate Q, K, V projections

Support for encoder hidden states in cross-attention

Position bias support

Causal masking for decoder self-attention

Dropout for regularization

T5Block Class:
Each block can function as encoder or decoder:

Self-attention with pre-norm

Cross-attention (decoder only)

Feed-forward network with ReLU activation

Multiple residual connections

Layer normalization after each sub-layer

SimpleT5 Class:
Complete encoder-decoder architecture:

Shared embedding matrix

Encoder with stacked blocks

Decoder with stacked blocks

Separate layer norms for encoder and decoder

Support for both encoding and decoding

Part 3: Using Pre-trained Models
3.1 Loading Pre-trained Models
The assignment uses three pre-trained models from Hugging Face:

GPT-2:

Model size: 124 million parameters

Hidden dimension: 768

Number of layers: 12

Attention heads: 12

Tokenizer: Byte-Pair Encoding (BPE)

BERT-base-uncased:

Model size: 110 million parameters

Hidden dimension: 768

Number of layers: 12

Attention heads: 12

Tokenizer: WordPiece

T5-small:

Model size: 60 million parameters

Hidden dimension: 512

Number of encoder layers: 6

Number of decoder layers: 6

Attention heads: 8

Tokenizer: SentencePiece

3.2 Model Comparison
The notebook includes functions to compare these models:

Parameter Comparison:

Counts trainable parameters in each model

Visualizes parameter counts using bar charts

Shows relative model sizes

Attention Pattern Visualization:

Visualizes GPT's causal attention mask (lower triangular)

Visualizes BERT's full attention mask (all ones)

Compares the attention patterns side-by-side

Task Demonstration:

Runs each model on sample text

Shows output shapes and dimensions

Demonstrates different processing approaches

Part 4: Implementation Exercise
Exercise Objectives
Understand the differences between GPT, BERT, and T5 architectures

Implement attention mechanisms from scratch

Load and compare pre-trained models

Visualize attention patterns

Understand when to use each architecture

Solution Implementation
Model Loading:

python
def load_pretrained_models():
    gpt2_model = GPT2Model.from_pretrained('gpt2')
    bert_model = BertModel.from_pretrained('bert-base-uncased')
    t5_model = T5Model.from_pretrained('t5-small')
    return gpt2_model, bert_model, t5_model
Parameter Counting:

python
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
Model Comparison:

python
# Compare parameter counts
gpt_params = count_parameters(gpt2_model) / 1_000_000  # In millions
bert_params = count_parameters(bert_model) / 1_000_000
t5_params = count_parameters(t5_model) / 1_000_000
Key Learnings
Architecture Concepts
Self-Attention Mechanism: How models weigh the importance of different tokens

Multi-Head Attention: Using multiple attention heads to capture different relationships

Positional Encoding: Preserving sequence order information

Causal vs Bidirectional Attention: Understanding when to use each type

Residual Connections: Enabling deeper networks by preserving gradient flow

Layer Normalization: Stabilizing training through normalization

Model-Specific Concepts
GPT:

Autoregressive generation

Causal masking implementation

Next-token prediction training

Text generation capabilities

BERT:

Masked Language Modeling

Bidirectional context understanding

Next Sentence Prediction

Classification capabilities

T5:

Text-to-text framework

Span corruption training

Encoder-decoder architecture

Transformation capabilities

Implementation Concepts
Building transformer components from scratch

Understanding tensor shapes and dimensions

Implementing attention masks

Loading pre-trained models

Comparing model architectures

Visualizing model behavior

Setup Instructions
Prerequisites
bash
pip install torch transformers
pip install matplotlib numpy
pip install notebook
Environment Setup
Google Colab or local Jupyter notebook

Python 3.6 or higher

GPU recommended for faster inference

Sufficient memory for model loading

Common Issues and Solutions
Issue	Solution
CUDA out of memory	Use smaller models or batch size
Tokenizer not found	Specify correct model name
Import errors	Install missing dependencies
Visualization not showing	Check matplotlib backend
Model loading slow	Download models once, cache locally
Quick Fixes
GPU Memory:

python
torch.cuda.empty_cache()  # Clear GPU memory
Tokenizer Handling:

python
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token  # Set padding token
Model to Device:

python
model = model.to(device)  # Move model to GPU/CPU
Assignment Checklist
□ Read about transformer architectures
□ Understood GPT architecture and implementation
□ Understood BERT architecture and implementation
□ Understood T5 architecture and implementation
□ Loaded pre-trained models successfully
□ Counted model parameters
□ Visualized attention patterns
□ Demonstrated model capabilities
□ Created architecture comparison
□ Implemented simplified transformer
□ Analyzed model outputs
□ Compared different architectures
Model Comparison Summary
Aspect	GPT	BERT	T5
Architecture	Decoder-only	Encoder-only	Encoder-Decoder
Attention	Causal	Bidirectional	Both
Training	Next-token	MLM + NSP	Text-to-Text
Generation	Yes	No	Yes
Understanding	Limited	Excellent	Good
Transformation	Moderate	Limited	Excellent
Parameter Size	~124M	~110M	~60M
Best For	Generation	Classification	Transformation
References
Resource	Link
Transformer Paper	https://arxiv.org/abs/1706.03762
GPT Paper	https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
BERT Paper	https://arxiv.org/abs/1810.04805
T5 Paper	https://arxiv.org/abs/1910.10683
Hugging Face Transformers	https://huggingface.co/docs/transformers/index
Attention Visualization	https://github.com/jessevig/bertviz
Author
Jazib Faisal
PureLogics (AI Bootcamp Student)
Week 7 Day 2 - GPT, BERT, and T5 Architectures