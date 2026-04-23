#  Smart Email Auto-Drafter (GenAI + RAG)

##  Overview

Smart Email Auto-Drafter is a Generative AI-based application that automatically generates professional emails from simple user inputs.
It uses a combination of **Retrieval-Augmented Generation (RAG)** and an **instruction-tuned language model** to produce high-quality, human-like emails.

---

##  Features

*  **Generative AI-based email drafting**
*  **RAG (Retrieval-Augmented Generation)** using templates
*  **Automatic email type detection** (request, complaint, invitation, etc.)
*  **Tone control** (formal / friendly)
*  **Fast generation using lightweight LLM**
*  **Interactive UI built with Gradio**

---

##  Architecture

User Input → Intent & Tone Detection → RAG (Template Retrieval) → LLM Generation → Output Email

---

##  Technologies Used

* Python 
* Gradio (UI)
* Hugging Face Transformers
* TinyLlama (Instruction-tuned LLM)
* ChromaDB (for RAG / template retrieval)
* Sentence Transformers (embeddings)

---

##  How It Works

1. User enters email request in plain language
2. System detects:

   * Email type (request, complaint, etc.)
   * Tone (formal / friendly)
3. Relevant templates are retrieved using RAG
4. LLM generates a complete email using:

   * User input
   * Retrieved templates
5. Output is structured into a proper email format

---

##  Example

### Input:

Request for Assignment Deadline Extension

* Need 2 more days
* Was unwell
* Will complete soon

### Output:

A properly structured professional email with greeting, body, and closing.

---

##  Project Structure

```
genai/
│── agent.py        # Intent + tone classification
│── rag.py          # Template retrieval (RAG)
│── generator.py    # LLM-based email generation
│── main.py         # Gradio UI
│── requirements.txt
```

---

##  How to Run

### 1. Install dependencies

```
pip install -r requirements.txt
```

### 2. Run the app

```
python main.py
```

### 3. Open browser

```
http://127.0.0.1:7860
```

---

##  Key Design Decisions

* Used **RAG** to improve contextual relevance
* Chose **lightweight LLM (TinyLlama)** for faster performance on CPU
* Designed prompts to **avoid copying input and ensure rewriting**
* Structured output to mimic real-world professional emails

---

##  Limitations

* Lightweight models may not match large LLM quality
* Performance depends on CPU capability
* Limited template dataset for RAG

---

##  Future Improvements

* Use larger models (Mistral / GPT) for better quality
* Add email personalization (names, roles)
* Integrate email sending feature
* Improve UI/UX

---

##  Conclusion

This project demonstrates a complete **GenAI pipeline** combining:

* Natural Language Processing
* Retrieval-Augmented Generation
* Large Language Models

to solve a real-world problem of automated email drafting.

---

##  Built With

Generative AI + RAG + lots of debugging 
