# Week 7 Day 3 - Fine-Tuning LLMs & Hugging Face

## Assignment Overview

This assignment focuses on working with pretrained Large Language Models (LLMs) using the Hugging Face Transformers ecosystem.

The practical work covers:

- Hugging Face Transformers
- Pretrained models
- Pipeline API
- Sentiment Classification
- Text Generation using GPT-2
- Generation parameter experimentation
- Named Entity Recognition (NER)
- Model discovery using Hugging Face Hub

The objective is to understand how pretrained transformer models can be used for real-world NLP tasks without training a model completely from scratch.

---

## Technologies & Libraries

- Python
- Hugging Face Transformers
- Hugging Face Hub
- DistilBERT
- BERT
- GPT-2
- Google Colab / Jupyter Notebook

---

## Part 1: Hugging Face Transformers

### What is Hugging Face?

Hugging Face is an AI and machine learning ecosystem that provides access to thousands of pretrained models, datasets, tokenizers, and tools for Natural Language Processing and other AI applications.

The `transformers` library makes it easier to load and use pretrained transformer-based models.

### Pipeline API

The Hugging Face `pipeline()` API provides a simple way to perform inference with pretrained models.

It handles several steps automatically:

1. Tokenization
2. Model loading
3. Input preprocessing
4. Model inference
5. Output processing

Example:

```python
from transformers import pipeline

sentiment = pipeline("sentiment-analysis")
Part 2: Sentiment Classification
Problem

Classify product reviews as positive or negative using a pretrained transformer model.

Pretrained Model
distilbert/distilbert-base-uncased-finetuned-sst-2-english
Implementation
from transformers import pipeline

sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)
Test Examples
examples = [
    "I really enjoyed the product!",
    "This is the worst experience ever.",
    "Your service is okay"
]

results = sentiment(examples)

for text, res in zip(examples, results):
    print(f"Text: {text}")
    print(f"Label: {res['label']}")
    print(f"Score: {res['score']:.4f}")
Output

The model predicts:

Positive reviews → POSITIVE
Negative reviews → NEGATIVE

The model also provides a confidence score for each prediction.

Observation

The selected SST-2 model performs binary sentiment classification. It does not contain a separate NEUTRAL class, so neutral or mixed statements are classified as either positive or negative.

Part 3: Text Generation with GPT-2
Problem

Generate text using a pretrained GPT-2 language model.

Pretrained Model
gpt2
Implementation
generator = pipeline(
    "text-generation",
    model="gpt2"
)

prompt = "Artificial Intelligence is changing the world."

out = generator(
    prompt,
    max_new_tokens=30,
    temperature=1.0,
    top_k=5,
    do_sample=True,
    num_return_sequences=1
)

print(out[0]["generated_text"])

GPT-2 generates text autoregressively by predicting the next token based on the previous context.

Part 4: Generation Parameter Experiments

The behavior of a text-generation model can be controlled using different generation parameters.

4.1 Max New Tokens

max_new_tokens controls the maximum number of new tokens generated after the input prompt.

Example:

max_new_tokens=30

Increasing this value allows the model to generate longer responses.

4.2 Temperature

Temperature controls the randomness of token selection.

Low Temperature
temperature = 0.2

Produces more predictable and controlled output.

Higher Temperature
temperature = 1.0

Allows more variation and diversity in generated text.

4.3 Top-K

top_k limits the number of highest-probability candidate tokens considered during generation.

For example:

top_k=5

restricts token selection to the top 5 candidates.

A larger value such as:

top_k=50

allows more candidate tokens to participate in the generation process.

Experiment Summary
Experiment	Max New Tokens	Temperature	Top-K	Purpose
Experiment 1	30	1.0	5	Controlled candidate selection
Experiment 2	50	0.2	50	More predictable generation
Experiment 3	30	0.7	10	Balance between diversity and control
Key Observation

Changing generation parameters affects the behavior of the language model.

Lower temperature generally produces more predictable text.
Higher temperature allows more variation.
Smaller top_k restricts the candidate token pool.
Larger top_k provides more candidate choices.
Increasing max_new_tokens allows longer generated output.
Part 5: Named Entity Recognition
Problem

Identify named entities from a text snippet using a pretrained transformer model.

Pretrained Model
dslim/bert-base-NER
Implementation
ner = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

text = """
I am Jazib Faisal currently learning Python and
Artificial Intelligence at PureLogics.
"""

entities = ner(text)

for entity in entities:
    print(
        f"Entity: {entity['word']}"
        f" | Label: {entity['entity_group']}"
        f" | Score: {entity['score']:.4f}"
    )
What is NER?

Named Entity Recognition identifies important entities in text and assigns them to categories.

Common categories include:

PER → Person
ORG → Organization
LOC → Location
MISC → Miscellaneous
Example
Jazib Faisal → Person
PureLogics → Organization

The model also provides a confidence score for each detected entity.

Part 6: Hugging Face Model Hub

Hugging Face provides a Model Hub where pretrained models can be discovered according to different tasks.

Example:

from huggingface_hub import HfApi

api = HfApi()

models = api.list_models(
    task="summarization",
    limit=5
)

for model in models:
    print(model.modelId)

This allows developers to programmatically discover pretrained models for specific NLP tasks.

Part 7: Key Learnings
Hugging Face
Understanding the Hugging Face ecosystem
Using the Transformers library
Working with pretrained models
Using the Pipeline API
NLP Tasks
Sentiment Classification
Text Generation
Named Entity Recognition
Question Answering
Model discovery
Model Understanding
DistilBERT for sentiment classification
GPT-2 for text generation
BERT-based model for NER
Text Generation
Understanding temperature
Understanding top_k
Understanding max_new_tokens
Experimenting with generation behavior
Practical Skills
Loading pretrained models
Running inference
Processing model outputs
Comparing model behavior
Selecting appropriate models for NLP tasks
Part 8: Assignment Checklist
 Installed Hugging Face Transformers
 Loaded pretrained models
 Used the Hugging Face Pipeline API
 Implemented sentiment classification
 Tested sentiment classification on multiple examples
 Implemented GPT-2 text generation
 Experimented with temperature
 Experimented with top_k
 Experimented with max_new_tokens
 Implemented Named Entity Recognition
 Used a pretrained BERT-based NER model
 Explored Hugging Face Model Hub
 Analyzed model outputs
Part 9: Conclusion

This practical provided hands-on experience with pretrained transformer models through the Hugging Face ecosystem.

Instead of building NLP models from scratch, pretrained models can be loaded and adapted for different tasks using simple pipelines.

The experiments demonstrated how the same ecosystem can be used for different applications including sentiment analysis, text generation, and named entity recognition.

The generation experiments also demonstrated that model parameters such as temperature, top-k, and maximum generated tokens can significantly influence the behavior and output of language models.

References
Resource	Link
Hugging Face	https://huggingface.co/
Transformers Documentation	https://huggingface.co/docs/transformers/
Hugging Face Model Hub	https://huggingface.co/models
GPT-2 Model	https://huggingface.co/gpt2
DistilBERT SST-2	https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
BERT NER Model	https://huggingface.co/dslim/bert-base-NER
Author

Jazib Faisal

PureLogics — Python & AI Bootcamp
Week 7 Day 3 — Fine-Tuning LLMs & Hugging Face