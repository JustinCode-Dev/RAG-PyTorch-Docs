# RAG Pytorch Docs


https://github.com/user-attachments/assets/c0a07e64-b9f8-4e2e-bd93-1991d2c1c8e8


RAG from scratch over PyTorch tutorials: BM25 vs dense vs hybrid vs reranker, with retrieval evaluation.

## Table of Contents
* [Installation](#installation)
* [Methodology](#methodology)
* [Evaluation Result](#evaluation-result)
* [Observation](#observation)
* [Limitations](#limitations)
* [RAG Workflow](#rag-workflow)
* [License](#license)
* [Acknowledgments & Disclaimer](#acknowledgments--disclaimer)

## Installation
1. Clone the repository
    ```bash
    git clone https://github.com/JustinCode-Dev/RAG-PyTorch-Docs.git
    cd RAG-PyTorch-Docs
    ```
2. Create a virtual environment
    ```bash
    python -m venv venv
    venv\Scripts\activate  # Windows
    source venv/bin/activate  # macOS/Linux
    ```
3. Install dependencies
    ```bash
    pip install -r requirements.txt
    ```
4. Data setup
   ```bash
    git clone --filter=blob:none --no-checkout https://github.com/pytorch/tutorials.git _tmp_tutorials
    git -C _tmp_tutorials sparse-checkout init --cone
    git -C _tmp_tutorials sparse-checkout set beginner_source
    git -C _tmp_tutorials checkout 5277794075fd393cf24f139ac978f96bc06b5aa3

    mkdir -p data
    mv _tmp_tutorials/beginner_source data/beginner_source
    ```
    Linux / macOS / Git Bash:
    ```bash
    rm -rf _tmp_tutorials
    ```
    Windows PowerShell:
    ```powershell
    Remove-Item -Recurse -Force _tmp_tutorials
    ```
5. Pull the model from Ollama
    ```bash
    ollama pull gemma4:e4b
    ```
    >[!IMPORTANT] 
    >Make sure you already have the Ollama app installed and running.

6. Run the app
    ```bash
    streamlit run app.py
    ```

> [!NOTE]
> If you only want to run the evaluation, you can skip steps 5 and 6.
    
## Methodology
![RAG Evaluation WorkFlow](assets/rag_eval_workflow_dark.png#gh-dark-mode-only)
![RAG Evaluation WorkFlow](assets/rag_eval_workflow.png#gh-light-mode-only)
---

**Corpus (Pytorch tutorials)** — This project uses the `beginner_source` subset of the PyTorch Tutorials repository (Commit `5277794075fd393cf24f139ac978f96bc06b5aa3`).

**Chunking (Recursive)** — Uses **Recursive Split** to separate corpus into small chunks of text `chunk_size=700`, before being saved to a `.json` file.

**Embedding** — The chunks are embedded with model **all-MiniLM-L6-v2**, before being saved to a `.npy` file.

**Question & Ground Truth** — Question and the ground truth are made from the available corpus, questioning different types of topics. The ground truth refers to the relevant chunk from the answer, kept in one simple sentence.

**Dense & BM25 Retrieval** —  For **dense**, it processes embedded chunks and embedded query, by going through **cosine similarity**, to measure the semantic alignment between query and chunk embeddings. For **BM25**, it uses a statistical ranking algorithm (an improved variant of TF-IDF) to score and retrieve chunks based on exact keyword overlap and document length normalization.

**Hybrid Retrieval** — From dense and BM25 retrieval results, hybrid retrieval takes each chunk's rank from each retrieval result, before being calculated with **Reciprocal Rank Fusion (RRF)** (c=60).

**Rerank Post-Retrieval** — Takes candidate from the retrieval results (this project uses hybrid as the candidate, k=30) the retrieval results are then scored and reranked by cross-encoder model. This project evaluated both `cross-encoder/ms-marco-MiniLM-L6-v2` and `BAAI/bge-reranker-base`.

**Evaluating** — Each retrieval result is filtered with **substring matching** to find the relevant chunks. After that, the top rank for each question is stored in a dictionary. Using the stored ranks, the pipeline computes retrieval metrics such as MRR and Recall@k, before saving them to a `.json` file.

## Evaluation Result
| Pipeline Stage | MRR | Recall@1 | Recall@3 | Recall@5 | Recall@10 | None Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense Retrieval | 0.3545 | 0.2105 | 0.4211 | 0.4211 | **0.7368** | **2** |
| BM25 Retrieval | 0.4163 | 0.2632 | 0.5263 | 0.6316 | 0.6842 | 5 |
| Hybrid Retrieval | **0.5876** | **0.4737** | **0.6842** | **0.7368** | **0.7368** | 3 |
| Hybrid + Rerank (`BAAI/bge-reranker-base`) | 0.5591 | **0.4737** | 0.5789 | 0.6842 | 0.6842 | 3 |
| Hybrid + Rerank (`ms-marco-MiniLM-L6-v2`) | 0.396 | 0.2105 | 0.5789 | 0.6316 | 0.6316 | 3 |

## Observation

* Based on the results, questions 3, 8, and 13 were consistently labeled `None` across the tested methods, with the exception of question 13 under the dense method, where it was retrieved at rank 28.
* In the evaluation, BM25 produced the highest number of `None` results. This aligns with its lexical (keyword-based) nature, where queries using synonyms or paraphrased terms fail to match exact keywords in the documents.
* Dense retrieval produced the fewest `None` results (2), one fewer than hybrid and rerank retrieval (3). However, this does not indicate that dense outperforms hybrid or rerank, as both achieved **higher MRR and Recall** scores. Given the relatively small test set (20 questions), this difference of a single item may simply be noise.
* The results show that `BAAI/bge-reranker-base` achieved **higher MRR and Recall** scores than `ms-marco-MiniLM-L6-v2`. This is likely because `ms-marco-MiniLM-L6-v2` is a smaller, distilled model (6 layers, ~22M parameters) built for speed and trained almost exclusively on MS MARCO, whereas `BAAI/bge-reranker-base` has more capacity (12 layers, ~278M parameters) and was trained on a broader, more diverse mix of datasets.

### Hypothesis
The missed retrievals labeled None may be partially caused by the strictness of **substring matching** rather than a complete retrieval failure. There are different approaches to filter each retrieved chunk, such as LLM-as-a-judge or embedding similarity, each of which could lead to different results. 

### Initial Investigation
This project uses **substring matching** to filter each retrieved chunk. To validate the hypothesis, I ran a small check using the **LLM-as-a-judge** method and a slightly different configuration (hybrid top-5 in the app vs. top-30 candidates in the evaluation) on three questions (q003, q008, and q013) that were labeled `None` before. The results suggest that some `None` cases are false misses caused by the strictness of substring matching, as shown below:

**q003:** Besides a context manager, how do I get a tensor that no longer tracks gradients?\
**Source**: `[1] introyt/autogradyt_tutorial.py`, `[3] blitz/autograd_tutorial.py`\
**LLM's answer for that question:** 
>You can obtain a tensor that no longer tracks gradients using the detach() method or by modifying the tensor's gradient tracking attribute.
>
>To create a copy of a tensor that is completely disconnected from the history of computations, use the detach() method of the Tensor object [1]. Separately, you can stop a tensor from being tracked by the gradient computation DAG by setting its requires_grad attribute to False [3]. It is important to note that the output tensor of an operation will require gradients even if only one of the input tensors has requires_grad=True [3].

**q008:** Is the computation graph fixed, or can it change between iterations?\
**Source**: `[1] nlp/advanced_tutorial.py`, `[3] nlp/advanced_tutorial.py`, `[4] examples_nn/dynamic_net.py`, `[5] nlp/advanced_tutorial.py`\
**LLM's answer for that question:**
>The computation graph does not have to be fixed; in dynamic toolkits, a new graph can be generated for every single instance [1][3]. In contrast, a static toolkit defines and compiles the graph only once, which is then used to process multiple instances [3]. Because each forward pass in a dynamic system builds a new computation graph, it supports the use of standard Python control-flow mechanisms, such as conditional statements or loops, when defining the model's forward pass [4]. Furthermore, the structure of the computation graph may even depend on the specific training instance [5].

**q013:** Why do practitioners usually avoid using the sigmoid activation function in deep networks?\
**Source**: `[3] nlp/deep_learning_tutorial.py`\
**LLM's answer for that question:**
>According to the documents, while the sigmoid function (σ(x)) may have been taught as the default non-linearity in introductory AI courses, practitioners generally avoid it in practice [3]. However, the specific reason for this avoidance is not fully provided in the text.

For 2 out of 3 questions, the relevant answer was retrieved. Most of them were retrieved from different files rather than the source files the questions were based on. Except for the **q013**, but the retrieved chunk is not containing the answer.

## Limitations
**Chunking & Text Embedding Model** — Because the `chunk_size` is only **700 characters** due to the model's small token limit, important parts may be truncated, leading retrieval to fetch chunks that do not contain the answer, as shown in the test results for **q013** above. 

The chunk that the LLM used was:
>"# longer the case, and we can build much more powerful models.\n#\n# There are a few core non-linearities.\n# :math:`\\tanh(x), \\sigma(x), \\text{ReLU}(x)` are the most common. You are\n# probably wondering: \"why these functions? I can think of plenty of other\n# non-linearities.\" The reason for this is that they have gradients that\n# are easy to compute, and computing gradients is essential for learning.\n# For example\n#\n# .. math::  \\frac{d\\sigma}{dx} = \\sigma(x)(1 - \\sigma(x))\n#\n# A quick note: although you may have learned some neural networks in your\n# intro to AI class where :math:`\\sigma(x)` was the default non-linearity,\n# typically people shy away from it in practice. This is because the"

however, the one containing the answer is actually the next chunk that was not retrieved:
>"# typically people shy away from it in practice. This is because the\n# gradient *vanishes* very quickly as the absolute value of the argument\n# grows. Small gradients means it is hard to learn. Most people default to\n# tanh or ReLU.\n#\n# In pytorch, most non-linearities are in torch.functional (we have it imported as F)\n# Note that non-linearites typically don't have parameters like affine maps do.\n# That is, they don't have weights that are updated during training.\ndata = torch.randn(2, 2)\nprint(data)\nprint(F.relu(data))\n\n######################################################################\n# Softmax and Probabilities\n# ~~~~~~~~~~~~~~~~~~~~~~~~~\n#"

## RAG Workflow
![RAG WorkFlow](assets/rag_workflow_dark.png#gh-dark-mode-only)
![RAG WorkFlow](assets/rag_workflow.png#gh-light-mode-only)
---
![RAG WorkFlow Output](assets/LLM_RAG_workflow_dark.png#gh-dark-mode-only)
![RAG WorkFlow Output](assets/LLM_RAG_workflow.png#gh-light-mode-only)
---
**Context for LLM** — Fuses retrieval result (chunk and source) with user input (question) to provide context to help the LLM answer more accurately. Uses this format for the context: **context:...\n source:...\n\n question:...**.

**Large Language Model** — Uses open weight model **gemma4:e4b** for this RAG project. This model is an ~8B parameter model, with effective 4.5B parameter footprint via per-layer embeddings. The model receives the context, with a `system_prompt` that instructs the LLM to answer only from the retrieved context and flag which context it uses with square bracket and number in it, click here to see the [Example](#initial-investigation). The answer is then displayed in the web app, alongside the sources.

## License
This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgments & Disclaimer
>[!NOTE] 
>* **Source material:** Evaluation ground truth snippets and corpus instructions are based on [PyTorch Tutorials](https://github.com/pytorch/tutorials), licensed under the BSD 3-Clause License. See [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md) for the full license text.
>* **Disclaimer:** This is an independent, unofficial project and is not affiliated with, endorsed by, or sponsored by PyTorch or The Linux Foundation. PyTorch is a trademark of The Linux Foundation.
