# AI Email AutoDraft

An intelligent email drafting assistant that generates clear, professional, and context-aware emails from a simple one-line description. Built using a multi-step agent pipeline, Retrieval-Augmented Generation (RAG), and a fine-tuned lightweight language model — runs fully locally with no cloud API or internet dependency.

---

## Problem Statement

Writing professional emails is a common but challenging task — especially for students, non-native English speakers, and busy professionals. People struggle with tone, structure, and phrasing. Existing tools like grammar checkers help with language but cannot understand the *purpose* of an email — whether it is a request, complaint, follow-up, or invitation — and cannot adapt accordingly.

This project addresses that gap with an end-to-end AI pipeline that understands context and generates professionally structured emails automatically.

---

## Architecture
```text
User Input (brief email goal)
|
v
┌──────────────────────────────────────────────────────────┐
│                 Email Agent Orchestrator                  │
│                                                          │
│  Classify → Select Tone → Retrieve → Generate → Validate │
│  email type   & structure   RAG        few-shot  QA check│
└──────────────────────────────────────────────────────────┘
|                              |
v                              v
RAG System                     LLM Engine
sentence-transformers           TinyLlama
ChromaDB vector store           instruction-tuned
|                              |
└──────────────┬───────────────┘
v
Professional Email
structured & polished
```
---

## Features

- **Generative AI email drafting** — complete professional emails from one sentence
- **Multi-step agent pipeline** — classify, tone-select, retrieve, generate, validate
- **RAG-based template retrieval** — ChromaDB + sentence-transformers for semantic search
- **Automatic email type detection** — request, complaint, follow-up, invitation, apology
- **Tone control** — formal or friendly, detected automatically from context
- **Lightweight LLM** — TinyLlama runs on CPU, no GPU needed
- **Interactive UI** — built with Gradio, runs in the browser
- **Robust fallbacks** — three-level fallback chain, never crashes or returns empty output

---

## How It Works

### Step 1 — Classify Email Type
The agent reads the user's input and classifies it into one of five categories: `request`, `follow_up`, `complaint`, `invitation`, or `apology`.

### Step 2 — Select Tone & Structure
Based on context clues, the agent decides the tone — `formal` for professors and managers, `friendly` for teammates and peers.

### Step 3 — Retrieve (RAG Search)
The user's input is converted into a vector embedding using `sentence-transformers`. ChromaDB is queried for the top 2 semantically similar templates matching the email type and tone. Meaning-based search means "ask for more time" and "request a deadline extension" return the same results.

### Step 4 — Generate (Few-Shot)
The retrieved templates + user input are fed into TinyLlama as a structured prompt. The templates act as few-shot examples showing the model the correct style, tone, and structure to follow.

### Step 5 — Validate (QA Check)
The output is checked for missing greetings, unfilled placeholders like `[Your Name]`, and incoherent or too-short content. If it passes, the email is returned. If not, it is regenerated.

---

## Example

**Input:**
Request for Assignment Deadline Extension — was unwell, need 2 more days

**Output:**
Dear Professor,
I hope you are doing well. I am writing to respectfully request a short
extension for the upcoming deadline. Unfortunately, I was unwell over the
past few days and was unable to complete the assignment as planned.
I would be grateful if you could grant me an additional two days. I assure
you I will submit the work by then and am happy to provide any additional
context if needed.
Sincerely,
[Your Name]

---

## Project Structure
```text
ai-email-autodraft/
├── agent.py            # Email agent — intent classification + tone detection
├── rag.py              # RAG system — ChromaDB + sentence-transformers retrieval
├── generator.py        # LLM wrapper — TinyLlama generation + prompt construction
├── main.py             # Gradio UI — browser interface
├── requirements.txt    # Python dependencies
└── README.md
```
---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language Model | TinyLlama (instruction-tuned) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector Store | ChromaDB |
| UI | Gradio |
| Framework | Hugging Face Transformers |
| Language | Python 3.10+ |

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
python main.py
```

### 3. Open in browser
http://127.0.0.1:7860

---

## Email Types Supported

| Type | Example Input |
|------|--------------|
| `request` | "Ask my professor for a deadline extension" |
| `follow_up` | "Follow up with HR about my job application" |
| `complaint` | "Complain about a delayed delivery to support" |
| `invitation` | "Invite colleagues to a team lunch event" |
| `apology` | "Apologize to a client for missing a meeting" |

---

## Key Design Decisions

- **RAG over pure generation** — retrieved templates dramatically improve tone consistency and structure. The LLM doesn't invent style from scratch — it follows proven examples.
- **TinyLlama over large models** — runs on CPU with no cloud dependency. Fast enough for real-time use.
- **Agent pipeline over single prompt** — breaking the task into 5 focused steps produces far better output than one generic prompt.
- **Three-level fallback** — ChromaDB result → type-only match → generic template. The system always returns something useful.
- **Structured prompt design** — prompts are engineered to prevent the model from copying the input verbatim and to enforce professional rewriting.

---

## Evaluation Metrics

| Category | Metric |
|----------|--------|
| Response Quality | Appropriateness Score (1–5) |
| Response Quality | Tone Match Accuracy (% matching formal/friendly) |
| RAG Performance | Retrieval Precision at K |
| RAG Performance | Context Relevance Score (cosine similarity) |
| System Efficiency | Response Generation Time (avg latency) |
| System Efficiency | Human Approval Rate (% accepted without edits) |
| User Satisfaction | CSAT Score |
| User Satisfaction | Human Preference vs baseline template |

---

## Limitations

- Lightweight models may not match the output quality of large commercial LLMs
- Performance depends on CPU capability — slower on low-end machines
- Template dataset for RAG is currently limited in size
- Fine-tuning not yet integrated into the live pipeline

---

## Future Improvements

- Integrate larger models (Mistral, Llama 3) for higher quality output
- Add email personalization — names, roles, company context
- Integrate direct email sending (Gmail/Outlook API)
- Expand RAG template database across more domains
- Add LoRA fine-tuning on Enron corpus for better professional tone

---

## Real-World Relevance

This project demonstrates techniques used in production AI systems:

- **RAG** powers ChatGPT plugins, Perplexity, and enterprise knowledge bases
- **Agent pipelines** are the foundation of LangChain, AutoGPT, and Claude's tool use
- **Few-shot prompting** is the standard technique for guiding LLM output style
- **ChromaDB** is widely used in production RAG systems for fast vector retrieval

---

## Built With

Generative AI · RAG · TinyLlama · ChromaDB · Gradio · lots of debugging

---

## Authors

**Team Project — PES University**
Domain: Generative AI / Natural Language Processing
