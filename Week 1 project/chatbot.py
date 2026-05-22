import sys
import os
from datetime import datetime

# ==========================================
# CONSTANTS & TERMINAL STYLING (ANSI CODES)
# ==========================================
# Rich gradients and curated HSL-like palettes for premium terminal output
COLOR_HEADER = "\033[95m"     # Light Magenta
COLOR_PRIMARY = "\033[96m"    # Cyan
COLOR_SUCCESS = "\033[92m"    # Green
COLOR_WARNING = "\033[93m"    # Yellow
COLOR_ERROR = "\033[91m"      # Red
COLOR_RESET = "\033[0m"       # Reset styles
COLOR_BOLD = "\033[1m"        # Bold
COLOR_DIM = "\033[2m"         # Dim text


def print_banner():
    """Prints a styled startup banner representing System 2 Deterministic Guardrails."""
    banner = f"""
{COLOR_PRIMARY}┌─────────────────────────────────────────────────────────────┐
│                 {COLOR_BOLD}SYSTEM 2 DETECTIVE ENGINE{COLOR_RESET}{COLOR_PRIMARY}                 │
│         Rule-Based AI Chatbot - Industrial Training         │
│             {COLOR_DIM}Batch: 2026 | Powered by DecodeLabs{COLOR_RESET}{COLOR_PRIMARY}             │
└─────────────────────────────────────────────────────────────┘{COLOR_RESET}
    """
    print(banner)
    print(f"{COLOR_BOLD}Aegis:{COLOR_RESET} Initialization complete. Deterministic guardrails active.")
    print(f"{COLOR_DIM}Type {COLOR_BOLD}'help'{COLOR_RESET}{COLOR_DIM} to view capabilities, or {COLOR_BOLD}'exit'{COLOR_RESET}{COLOR_DIM} to quit.{COLOR_RESET}\n")

# ==========================================
# PHASE 1: INPUT & SANITIZATION (I of IPO)
# ==========================================


def sanitize_input(raw_input_text: str) -> str:
    """
    Cleans and normalizes raw user input.

    1. Lowercases the text to ensure case-insensitivity.
    2. Strips trailing and leading whitespaces.
    3. Removes standard trailing punctuation (.?!,) to improve intent match rates.
    """
    if not raw_input_text:
        return ""

    # Lowercase & strip whitespace
    clean = raw_input_text.lower().strip()

    # Remove common trailing punctuation for robustness (e.g. "hello!" -> "hello")
    while clean and clean[-1] in ".?!,;:":
        clean = clean[:-1]

    return clean.strip()

# ==========================================
# PHASE 2: PROCESSING & STATE (P of IPO)
# ==========================================
# Dynamic Handlers & Static Responses stored in an O(1) Lookup Registry


def get_greeting() -> str:
    return (
        f"Greetings, human! I am {COLOR_PRIMARY}{COLOR_BOLD}jarvis{COLOR_RESET}, your System 2 "
        f"deterministic guardrail bot. I operate on precision, zero-hallucination control logic."
    )


def get_exit_message() -> str:
    return f"Terminating cycle. Goodbye! Keep your logic precise. {COLOR_SUCCESS}[System Offline]{COLOR_RESET}"


def get_capabilities() -> str:
    return (
        f"{COLOR_BOLD}Supported Intents & Queries:{COLOR_RESET}\n"
        f"  • {COLOR_PRIMARY}hello / hi / hey{COLOR_RESET}  - Initiate a connection\n"
        f"  • {COLOR_PRIMARY}help / commands{COLOR_RESET}   - List my deterministic capabilities\n"
        f"  • {COLOR_PRIMARY}about / identity{COLOR_RESET}  - Learn about my System 2 design\n"
        f"  • {COLOR_PRIMARY}status / how are you{COLOR_RESET}- Query my current system parameters\n"
        f"  • {COLOR_PRIMARY}joke{COLOR_RESET}               - Request a developer humor payload\n"
        f"  • {COLOR_PRIMARY}time{COLOR_RESET}               - Fetch dynamic system time (real-time calculation)\n"
        f"  • {COLOR_PRIMARY}decodelabs{COLOR_RESET}         - Retrieve information about DecodeLabs\n"
        f"  • {COLOR_PRIMARY}exit / bye / quit{COLOR_RESET}  - Shut down this chatbot session"
    )


def get_about() -> str:
    return (
        f"I am a {COLOR_BOLD}System 2 Deterministic Logic Engine{COLOR_RESET}.\n"
        f"Unlike System 1 (probabilistic models prone to hallucinations), my responses "
        f"are routed via key-value mappings with constant-time {COLOR_SUCCESS}O(1) algorithmic efficiency{COLOR_RESET}.\n"
        f"In professional architectures, bots like me act as safety guardrails on top of LLMs."
    )


def get_status() -> str:
    return (
        f"Current Status: {COLOR_SUCCESS}Operational{COLOR_RESET}\n"
        f"  - Entropy: 0.0% (Perfect predictability)\n"
        f"  - Memory footprint: Minimal\n"
        f"  - Algorithmic Complexity: O(1) Hash Map Routing"
    )


def get_joke() -> str:
    import random
    jokes = [
        "Why do programmers wear glasses? Because they can't C#.",
        "There are 10 types of people in the world: those who understand binary, and those who don't.",
        "How many programmers does it take to change a light bulb? None, that's a hardware problem.",
        "A SQL query goes into a bar, walks up to two tables and asks, 'Can I join you?'",
        "['hip', 'hip'] (hip hip array!)"
    ]
    return f"{COLOR_WARNING}[JOKE PAYLOAD]{COLOR_RESET} " + random.choice(jokes)


def get_decodelabs() -> str:
    return (
        f"{COLOR_HEADER}DecodeLabs{COLOR_RESET} is a premier technology incubator and training partner.\n"
        f"This chatbot represents Project 1 of the 2026 AI Engineering Internship track, "
        f"designed to master control flow, deterministic systems, and computational efficiency."
    )


def get_time() -> str:
    """Calculates and returns the current time dynamically."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"The current system time is: {COLOR_SUCCESS}{now}{COLOR_RESET}"


def get_fallback() -> str:
    """Default fallback when no exact intent is mapped in the dictionary lookup."""
    return (
        f"{COLOR_ERROR}Intent Unrecognized.{COLOR_RESET} jarvis guardrails prevented hallucination.\n"
        f"Type {COLOR_PRIMARY}'help'{COLOR_RESET} to view valid commands."
    )


# The O(1) Response Registry mapping intents (keys) to handler functions (values)
INTENT_REGISTRY = {
    # Greetings
    "hello": get_greeting,
    "hi": get_greeting,
    "hey": get_greeting,
    "greetings": get_greeting,

    # Capabilities & help
    "help": get_capabilities,
    "commands": get_capabilities,
    "menu": get_capabilities,

    # System Info & About
    "about": get_about,
    "identity": get_about,
    "who are you": get_about,

    # Status
    "status": get_status,
    "how are you": get_status,
    "how's it going": get_status,

    # Joke
    "joke": get_joke,
    "tell me a joke": get_joke,

    # DecodeLabs
    "decodelabs": get_decodelabs,
    "decode labs": get_decodelabs,

    # Time (dynamic lookup)
    "time": get_time,
    "date": get_time,
    "what time is it": get_time,

    # Exits
    "exit": get_exit_message,
    "quit": get_exit_message,
    "bye": get_exit_message,
    "goodbye": get_exit_message
}


def process_intent(clean_input: str) -> str:
    """
    Core of the Logic Skeleton.
    Uses Python dict.get() for atomic constant-time O(1) lookup & fallback execution.
    """
    # Fetch the handler function from the registry, default to the fallback function
    handler = INTENT_REGISTRY.get(clean_input, get_fallback)

    # Execute the handler and return the response string
    return handler()

# ==========================================
# PHASE 3: OUTPUT & FEEDBACK LOOP (O of IPO)
# ==========================================


def main():
    """Runs the main infinite interaction loop (The Heartbeat)."""
    # Clear screen on Windows or Unix for clean presentation
    os.system('cls' if os.name == 'nt' else 'clear')

    print_banner()

    while True:
        try:
            # Gather Input
            raw_user_input = input(f"{COLOR_BOLD}You:{COLOR_RESET} ")

            # Sanitization (Phase 1)
            clean_input = sanitize_input(raw_user_input)

            # If the user inputted nothing (just hit Enter), skip loop
            if not clean_input:
                continue

            # Process Intent (Phase 2)
            response = process_intent(clean_input)

            # Output (Phase 3)
            print(f"{COLOR_PRIMARY}{COLOR_BOLD}jarvis:{COLOR_RESET} {response}\n")

            # Exit evaluation (Check if this was an exit intent)
            if clean_input in ["exit", "quit", "bye", "goodbye"]:
                break

        except (KeyboardInterrupt, EOFError):
            # Graceful handle for Ctrl+C or EOF
            print(
                f"\n{COLOR_PRIMARY}{COLOR_BOLD}jarvis:{COLOR_RESET} {get_exit_message()}\n")
            break


if __name__ == "__main__":
    main()
