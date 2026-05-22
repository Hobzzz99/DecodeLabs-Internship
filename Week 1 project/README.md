# DecodeLabs AI Engineering Internship — Project 1

## Topic: The Rule-Based AI Chatbot (System 2 Deterministic Guardrails)
**Batch: 2026**

Welcome to your first milestone! This repository contains the complete implementation of **Project 1: The Rule-Based AI Chatbot**, built in accordance with the DecodeLabs Industrial Training specifications.

In modern AI deployments, rule-based logic is essential. It serves as a **System 2 Deterministic Guardrail** (similar to frameworks like NVIDIA NeMo or Llama Guard) sitting on top of large, probabilistic models (System 1) to filter inputs, enforce safety, guarantee zero-hallucination outputs, and ensure enterprise compliance.

---

## 🏗️ Architecture: The IPO Model

The chatbot is strictly organized around the standard **IPO (Input-Process-Output)** model:

```mermaid
graph LR
    A["Raw Input ('Hello!')"] --> B["1. INPUT (Sanitization)"]
    B --> C["2. PROCESS (O(1) Dictionary Lookup)"]
    C --> D["3. OUTPUT (Styled Terminal Response)"]
    style B fill:#e1f5fe,stroke:#0288d1,stroke-width:2px
    style C fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    style D fill:#fff8e1,stroke:#fbc02d,stroke-width:2px
```

1. **Input (Sanitization & Normalization)**:
   The bot converts user input to lowercase, strips trailing/leading whitespaces, and removes trailing punctuation marks (e.g. `!`, `?`, `.`) so that `"hello!"`, `"  hello  "`, and `"HELLO"` are all treated identically.
2. **Process (O(1) Dictionary Mapping)**:
   Instead of using an inefficient `if-elif` conditional ladder (which has a linear complexity of $O(n)$ and presents high technical debt), this bot maps intents to **callable handler functions** in a registry dictionary, achieving constant-time $O(1)$ algorithmic efficiency.
3. **Output**:
   Responses are styled dynamically using ANSI escape sequences for a vibrant and professional Command-Line Interface (CLI) experience.

---

## 🚀 Getting Started

### Prerequisites
* Python 3.6 or higher installed on your system.

### Running the Chatbot
To start the interactive chatbot, run:
```powershell
python chatbot.py
```

Inside the interactive shell:
* Try typing greetings: `hello`, `hi`, `hey`
* Query its identity: `about` or `who are you`
* Query capabilities: `help`
* Request dynamic features: `time` or `date`
* Trigger a random joke: `joke`
* View system specs: `status`
* Shut down the chatbot safely: `exit`, `quit`, or `bye`

---

## 🧪 Automated Testing

This project includes a dedicated unit test suite that asserts the correctness of the sanitization, O(1) dictionary routing, dynamic handlers, and fallback logic.

To run the automated tests, execute:
```powershell
python test_chatbot.py
```

All tests should pass, verifying that the chatbot architecture is completely stable, robust, and resilient to weird inputs!
