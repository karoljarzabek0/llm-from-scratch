# Training LLM from scratch

This repository contains my attempts at training a transformer based large language model and draws a lot of inspiration from the book "Build a Large Language Model (From Scratch)" by Sebastian Raschka, PhD.

The architecture of the model mimics the architecture of GPT-2 with varying number of parameters (up to ~400M). Some modifications include among using more efficient Grouped-Query Attention (compared to full sized attention, where every query head has its own key and value heads)

In the training of the model I used the Polish dump of Wikipedia. The dataset used turned out to be the main bottleneck because it contained around 1 billion tokens and according to the Chinchilla scaling laws the optimal token count for 400 million parameter model is 8 billion tokens. This means the model was severely undertrained.
