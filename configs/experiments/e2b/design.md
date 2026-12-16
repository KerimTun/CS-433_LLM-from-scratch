## Research Question

What is the impact of aggressive code-oriented SFT at fixed compute ?



## Hypothesis

Increased code specialization improves programming performance, potentially at the expense of math



### Mixture


- Magicoder	: Significantly increase
- MBPP : Increase
- GSM8K : Decrease
- TinyGSM : Decrease
- MetaMathQA : Exclude
- SmolTalk : Decrease


**References : E0 and E2**

Computational target : 85 SFT steps

Candidate selection : Sufficient simulated packed rows for 85 steps, preferably with a small margin



## Dataset Assessments


### Magicoder

#### Skills taught

various coding questions (ranging from "NLP problem using RNN encoder in pytorch", to "class definition that simulates multiplayer game", to "create program categorizes domain names based on ..." etc..). Example are medium lenghted

- Complexity: High
- Diversity: High
- Code relevance: High
- Proposed change: Increase


### MBPP

#### Skills taught

basic python functions for specific purpose. Each message from user contains a test that must be passed. (examples of cases : "fct. that check if triangle is valid", "fct. that converts list to tuple", "fct cnvrts string to tuple", "find sum of frst even and odd nb of given list", "fct. finds maximum run of upprcs characters in string",... + tests to pass for each). Examples are very short, so good for training budget (don't weigh to much).

- Complexity: Low
- Diversity: Mixed
- Code relevance: Medium
- Proposed change: Increase



### TinyGSM

#### Skills taught

all entries (user questions) start more or less with this statement : "Write a Python function solution() that computes and returns the numerical answer to this problem". Problems are not very diverse (primary school math questions ending like " How much money do you have left?"). Assistant answers are basic functions with docstring being the question it answers. Nothing complex at all in terms of code and maths.

- Complexity: Low
- Diversity: Low
- Code relevance: Medium
- Proposed change: Decrease

### GSM8K

#### Skills taught

mostly basic primary school math problems with solutions found with python code. Small to medium length. (tinyGSM already covers similar/more advanced although still basic problems that require to create a python function as answer).

- Complexity: Low
- Diversity: Low
- Code relevance: Low
- Proposed change: Decrease


### MetaMathQA

#### Skills taught

natural language primary school math questions. small to medium lengthed. not relevant to code.

- Complexity: Low
- Diversity: Low
- Code relevance: Low
- Proposed change: Remains Excluded



### SmolTalk


#### Skills taught

small talk between user and assistant. Contents range from "summarize this text" to a discussion on some topic (not code related), to question about "how to execute SQL script ..." (code related answer but not necessarily a program, more like step by step explanation of solution to query)). Low code relevance and Low math relevance. Content is too mixed with random subjects.. Examples are often medium lengthed tovery long, so consume more training budget.

- Complexity: Mixed
- Diversity: High
- Code relevance: Low
- Proposed change: Decrease

#### Observation :
data too mixed, often not related to code or math. Examples are long => consume more training budget without great learning benefit.



### Mixture

- Magicoder: Significantly increase (0.67 -> 1.45)
- MBPP: Increase (8 -> 17)
- GSM8K: Decrease (4 -> 0.5)
- TinyGSM: Decrease (1 -> 0.4)
- MetaMathQA: Remains excluded
- SmolTalk: Significantly decrease (0.5 -> 0.05)

**References: E0 and E2**

Computational target: 85 SFT steps.

Candidate selection: Sufficient simulated packed rows for 85 steps, preferably with a small margin.

Selected candidate: 87 estimated natural optimization steps, capped at 85 during training.
