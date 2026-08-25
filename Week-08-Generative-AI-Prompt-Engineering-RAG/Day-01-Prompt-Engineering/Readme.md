Week 8 --- Prompt Engineering: Day Assignment

Overview

This assignment covers practical Prompt Engineering activities
focused on writing clear instructions, controlling model outputs,
improving prompts iteratively, and understanding common LLM limitations.

The activities include prompting principles and tactics plus the
Iterative Prompt Development exercise.

Topics Covered

Clear and specific instructions

Delimiters

Structured output

Condition checking

Few-shot prompting

Giving the model time to think

Specifying task steps

Asking the model to work out a solution before evaluating another
solution

Specified output formats

Hallucinations and model limitations

Backslash (\) and newline handling

Iterative Prompt Development

Marketing copy generation

HTML output generation

Activity 1 --- Clear and Specific Instructions

The first activity demonstrates the importance of writing instructions
that clearly explain what the model should do.

A clear prompt reduces the chances of irrelevant or incorrect responses.

prompt = f"""
Summarize the text delimited by triple backticks
into a single sentence.

```{text}```
"""

Key Learning

A prompt does not necessarily need to be short. Additional context and
specific instructions can make the desired output clearer.

Activity 2 --- Structured Output

The model is asked to generate information in a specific structure.

The activity requests three fictional books and requires JSON with:

book_id

title

author

genre

Key Learning

Structured outputs such as JSON and HTML make model responses
easier to process and integrate into applications.

Activity 3 --- Checking Conditions

The model is given text and instructed to determine whether it contains
a sequence of instructions.

If instructions are present, the model must rewrite them as:

Step 1 - ...
Step 2 - ...
Step 3 - ...

If no instructions are present, it should return:

No steps provided.

Key Learning

A prompt can instruct an LLM to check whether specific conditions are
satisfied before producing an output.

Activity 4 --- Few-Shot Prompting

The model is shown an example of the desired input/output style and then
asked to produce another answer in the same style.

Key Learning

Few-shot prompting provides examples so the model can understand the
desired response style, pattern, or format.

Activity 5 --- Specify the Steps Required

The model is instructed to perform multiple tasks in a specific
sequence:

Summarize a text.

Translate the summary into French.

List the names appearing in the French summary.

Create a JSON object containing the required information.

Key Learning

Complex tasks can be made more reliable by explicitly defining the
required steps.

Activity 6 --- Specify the Output Format

The previous activity is improved by explicitly defining the expected
output format:

Text: <text to summarize>
Summary: <summary>
Translation: <summary translation>
Names: <list of names in summary>
Output JSON: <json with summary and num_names>

Key Learning

When the desired format is clearly specified, the model is more likely
to return a consistent and usable response.

Activity 7 --- Ask the Model to Work Out Its Own Solution

The activity demonstrates a problem with asking the model to judge a
student's mathematical answer directly.

The solar installation problem contains:

Land: $100 / square foot

Solar panels: $250 / square foot

Maintenance: $100,000 + $10 / square foot

The student's solution incorrectly gives:

450x + 100,000

The improved prompt instructs the model to:

Solve the problem itself.

Calculate the actual answer.

Compare the actual answer with the student's solution.

Decide whether the student's solution is correct.

Give the student a grade.

Actual Calculation

Let x be the number of square feet.

Land = 100x
Solar panels = 250x
Maintenance = 100,000 + 10x

Total = 100x + 250x + 100,000 + 10x
      = 360x + 100,000

Therefore:

Actual solution = 360x + 100,000

The student's solution is incorrect.

Key Learning

Instead of asking the model to immediately judge an answer, instruct it
to solve the problem independently first and then compare the
results.

Activity 8 --- Model Limitations: Hallucinations

The lesson demonstrates hallucination using:

AeroGlide UltraSlim Smart Toothbrush by Boie

Boie is a real company, but the product name used in the example is not
real.

The model nevertheless generates a confident product description
containing features that were not established as factual information.

Key Learning

LLMs can produce plausible-sounding information that is not actually
true.

This is known as hallucination.

Important factual information should therefore be verified rather than
accepted solely because the model sounds confident.

Activity 9 --- Backslash (\) Note

The course uses a backslash to make long prompt text fit across multiple
lines without inserting an actual newline character.

Example:

text = "This is a long sentence that continues on the next line."

The backslash tells Python to continue the statement.

The lesson also notes that newline characters may matter when working
with LLMs because prompt formatting can potentially affect model
performance.

Key Learning

Understand the difference between:

Python line continuation using \

An actual newline character such as \n

This section is explanatory and does not contain a separate
exercise.

Activity 10 --- Iterative Prompt Development

Objective

The objective is to generate marketing copy from a product fact sheet
and progressively improve the prompt based on problems identified in the
output.

The experiment uses the same mid-century inspired office chair fact
sheet from the course.

The fact sheet contains:

Product overview

Construction

Dimensions

Options

Materials

Country of origin

Iteration 1 --- Basic Product Description

The first prompt asks the model to generate a product description from
the chair's technical specifications.

prompt = f"""
Your task is to help a marketing team create a product
description for a retail website.

Write a product description based on the technical
specifications provided below.

Technical specifications:
```{fact_sheet_chair}```
"""

response = get_completion(prompt)
print(response)

Identified Problem

The generated description may be too long or may not focus on the most
useful information.

Iteration 2 --- Control the Length

A word limit is added.

prompt = f"""
Your task is to help a marketing team create a product
description for a retail website.

Write an attractive and professional product description
based on the technical specifications below.

Use no more than 60 words.

Technical specifications:
```{fact_sheet_chair}```
"""

response = get_completion(prompt)
print(response)

print("Word count:", len(response.split()))

Improvement

The response becomes more concise and suitable for retail website copy.

Iteration 3 --- Define the Target Audience

The prompt is refined for office furniture buyers and business
customers.

prompt = f"""
Your task is to help a marketing team create a product
description for a retail website.

The target audience is office furniture buyers and
business customers.

Write a professional product description that focuses on:
- durability
- materials
- adjustability
- customization options
- suitability for office environments

Use no more than 60 words.

Technical specifications:
```{fact_sheet_chair}```
"""

response = get_completion(prompt)
print(response)

Improvement

The model now has a clear audience and knows which product features
should receive attention.

Iteration 4 --- Add Structured Dimensions

The prompt is further refined to extract dimensions into a table.

prompt = f"""
Your task is to help a marketing team create a product
description for a retail website.

The target audience is office furniture buyers and
business customers.

Write a professional product description that focuses on:
- durability
- materials
- adjustability
- customization options
- suitability for office environments

Use no more than 60 words.

After the description, create a table titled
"Product Dimensions".

The table must contain two columns:
1. Dimension
2. Measurement

Include:
- Width
- Depth
- Height
- Seat Height
- Seat Depth

Use measurements in inches only.

Technical specifications:
```{fact_sheet_chair}```
"""

response = get_completion(prompt)
print(response)

Improvement

Important technical information is now organized in a clear table.

Iteration 5 --- Website-Ready HTML

The final prompt combines the previous improvements and requests HTML
output.

prompt = f"""
Your task is to help a marketing team create a product
description for a retail website.

The target audience is office furniture buyers and
business customers.

Write a professional and concise product description
based only on the technical specifications provided.

Focus on:
- durability
- materials
- adjustability
- customization options
- suitability for office and business environments

Use no more than 60 words.

After the description, create a table titled
"Product Dimensions".

The table must have exactly two columns:
1. Dimension
2. Measurement

Include:
- Width
- Depth
- Height
- Seat Height
- Seat Depth

Use measurements in inches only.

Format the complete response as HTML.
Place the product description inside a <div> element.
Place the dimensions inside a <table> element.

Technical specifications:
```{fact_sheet_chair}```
"""

response = get_completion(prompt)
print(response)

Render the HTML:

from IPython.display import display, HTML

display(HTML(response))

Iterative Development Summary

Iteration   Problem             Prompt Improvement

1           Basic output        Request product description
2           Too much text       Add 60-word limit
3           Wrong focus         Define target audience and priorities
4           Poor organization   Add dimensions table
5           Not website-ready   Request HTML formatting

Overall Learning Outcomes

1. Be Clear

Tell the model exactly what it needs to do.

2. Provide Context

Give the model the information required to complete the task.

3. Use Delimiters

Separate instructions from the content being analyzed.

4. Control the Output

Specify word limits, formats, structures, and required fields.

5. Use Examples

Few-shot prompting can demonstrate the style or pattern you want.

6. Break Down Complex Tasks

Multiple-step instructions can make complicated tasks easier to perform.

7. Verify Reasoning

For evaluation tasks, instruct the model to work out the solution
independently before judging another answer.

8. Be Aware of Hallucinations

LLMs can generate convincing but incorrect information.

9. Iterate

Prompt engineering is often a process of:

Prompt
  ↓
Generate
  ↓
Evaluate
  ↓
Identify Problem
  ↓
Refine Prompt
  ↓
Generate Again

Tools Used

Python

OpenAI API

python-dotenv

IPython

HTML

Jupyter Notebook

OpenAI API Helper Function

The course uses a helper function similar to:

def get_completion(prompt, model="gpt-3.5-turbo"):
    messages = [{"role": "user", "content": prompt}]
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=0
    )
    return response.choices[0].message["content"]

Note: The original course material uses an older OpenAI library/API
version. Current OpenAI SDK usage may differ.

Conclusion

This day's assignment demonstrates that effective prompt engineering is
not simply about asking an AI a question. It involves designing clear
instructions, controlling the desired output, checking results,
identifying weaknesses, and iteratively refining prompts.

The Iterative Prompt Development activity brings these concepts
together by progressively transforming a basic marketing prompt into a
structured, audience-focused, concise, and website-ready HTML generation
prompt.