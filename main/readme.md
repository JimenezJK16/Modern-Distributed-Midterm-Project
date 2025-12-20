# Multi-Agent LLM Collaboration for Sensor-Based Activity Recognition

This project investigates whether multi-agent collaboration among large language models (LLMs) can improve sensor-based human activity recognition (HAR) compared to single-agent inference.

Originally, our goal was to compare SensorLLM directly against a debating multi-agent LLM system. Due to computational and time constraints, running the full SensorLLM model end-to-end was not feasible. As a result, we pivoted to using SensorLLM-style textual representations derived from its training pipeline as inputs to a general-purpose LLM.

Specifically, we evaluate whether an instruction-tuned LLM (Qwen 2.5 7B) can correctly infer activity labels from high-level sensor descriptions, and whether a multi-agent debate mechanism improves prediction accuracy relative to a single-agent baseline. 

Note that we initially planned to use Gemini for the LLM due to its reasoning abilities and context window but Google slashed the API request limit a week before our presentation, leading to us changing our plans/implementation.

---

## Method Overview

- Sensor data from the MHEALTH dataset is processed into textual summaries, including:
  - Summary statistics
  - Trend descriptions
  - Correlation information
- These summaries are fed into:
  - A single LLM agent
  - A two-agent collaborative debate framework with optional judging
- Model outputs are constrained to a fixed set of activity labels and evaluated against ground truth.

All agents operate on identical inputs and share the same model architecture and decoding settings, allowing us to isolate the effect of collaboration itself.

---

## Repository Structure

- `CSC360__Project.ipynb`  
  Entry-point notebook used to generate sensor summaries and run evaluations.

- `qwen/har_llm_eval.py`  
  Core evaluation logic implementing:
  - Single-agent inference
  - Multi-agent collaboration and negotiation
  - Accuracy computation and logging

- `data/`  
  Contains processed sensor summaries derived from SensorLLM-style preprocessing.

---

## Notes and Limitations

- Originally, we intended to use Gemini as the AI agent due to its reasoning power, 
and high context window. Google severely decreased the API request limit a week before our presentation, resulting in a needed shift to the Qwen model.
- Sensor summaries are precomputed and provided as text inputs to the LLM.
- Due to practical constraints, experiments were run on small random samples.
- Results indicate that homogeneous multi-agent debate does not reliably improve accuracy when input representations are ambiguous.

---

## Key Takeaway

Multi-agent collaboration alone does not guarantee improved performance in sensor-based tasks when agents lack informational diversity and operate on highly condensed representations. Domain-specific sensor models remain critical for accurate human activity recognition.