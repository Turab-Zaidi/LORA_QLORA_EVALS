# Fine-Tuning FLAN-T5 for Medical Question Answering

This project explores and compares different techniques for adapting the `google/flan-t5-large` language model to a specialized medical question-answering task using the `lavita/ChatDoctor-HealthCareMagic-100k` dataset.

## Project Overview

The goal of this project was to evaluate the effectiveness of parameter-efficient fine-tuning (PEFT) methods against a standard prompting baseline. Three distinct approaches were implemented and evaluated:

1.  **LoRA (Low-Rank Adaptation):** Fine-tuning the model by training a small set of adapter weights while keeping the base model frozen. The model was trained in 16-bit precision.
2.  **QLoRA (Quantized LoRA):** A more memory-efficient fine-tuning approach where the base model is quantized to 4-bits before LoRA adapters are trained.
3.  **One-Shot Prompting Baseline:** Using the pre-trained base model without any fine-tuning. Performance is guided by providing a single, high-quality example of a question and answer within the prompt (in-context learning).

## Results Summary

All models were evaluated on a 10,000-sample subset of the validation set using two key metrics:
*   **ROUGE-L:** Measures the lexical overlap and the longest common subsequence between the generated and reference answers.
*   **BERTScore-F1:** Measures the semantic similarity between the generated and reference answers.

| Method | ROUGE-L | BERTScore-F1 | Notebooks |
| :--- | :--- | :--- | :--- |
| **One-Shot Prompting (Baseline)** | **0.0756** | **0.8306** | `oneshot-baseline-evaluation.ipynb` |
| **QLoRA Fine-Tuning** | 0.0427 | 0.8031 | `qlora-training.ipynb`, `qlora-evaluation.ipynb` |
| **LoRA Fine-Tuning** | 0.0399 | 0.8015 | `lora-training.ipynb`, `lora-evaluation.ipynb` |

## Analysis of Results

The evaluation yielded a surprising and insightful outcome: **the one-shot prompting baseline significantly outperformed both the LoRA and QLoRA fine-tuned models.**

*   **Effectiveness of Prompt Engineering:** The superior performance of the one-shot baseline highlights the power of effective prompt engineering. By providing a clear instruction and a single high-quality example, the base `flan-t5-large` model was able to generalize effectively to the medical domain for this task.
*   **Fine-Tuning vs. Prompting:** This result suggests that for this particular model and dataset, the fine-tuning process may not have been optimal or as effective as providing in-context examples. The fine-tuning might have suffered from issues like "catastrophic forgetting" or may have required more data or longer training to surpass the strong baseline.
*   **QLoRA vs. LoRA:**  QLoRA performed slightly better than LoRA. This demonstrates its value as a technique that not only conserves a significant amount of memory but can also maintain or slightly improve performance over standard LoRA.

This project serves as a strong case study on the importance of establishing a robust baseline and shows that advanced fine-tuning is not always a guaranteed improvement over simpler, well-designed prompting strategies.

## Repository Structure

*   `lora-training.ipynb`: Notebook for fine-tuning the `flan-t5-large` model using LoRA.
*   `lora-evaluation.ipynb`: Notebook for evaluating the performance of the LoRA-tuned model.
*   `qlora-training.ipynb`: Notebook for fine-tuning the `flan-t5-large` model using QLoRA with 4-bit quantization.
*   `qlora-evaluation.ipynb`: Notebook for evaluating the performance of the QLoRA-tuned model.
*   `oneshot-baseline-evaluation.ipynb`: Notebook for evaluating the baseline performance of the pre-trained `flan-t5-large` using one-shot prompting.