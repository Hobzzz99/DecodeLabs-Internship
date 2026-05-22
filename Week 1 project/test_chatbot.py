"""
DecodeLabs AI Engineering Internship - Project 1 Test Suite
Topic: Automated Unit Testing of the Rule-Based Chatbot Logic
Batch: 2026

This test suite uses Python's standard unittest library to verify that
input sanitization, dictionary-based intent routing, dynamic actions, and fallback
guards behave correctly under various input conditions.
"""

import unittest
from datetime import datetime
from chatbot import sanitize_input, process_intent, INTENT_REGISTRY, get_fallback

class TestChatbotLogic(unittest.TestCase):

    def test_input_sanitization_whitespace(self):
        """Verifies that trailing and leading whitespace is removed."""
        self.assertEqual(sanitize_input("  hello  "), "hello")
        self.assertEqual(sanitize_input("\tcommands\n"), "commands")

    def test_input_sanitization_lowercase(self):
        """Verifies that letters are converted to lowercase."""
        self.assertEqual(sanitize_input("HELLO"), "hello")
        self.assertEqual(sanitize_input("AbOuT"), "about")

    def test_input_sanitization_punctuation(self):
        """Verifies that trailing punctuation is stripped for match robustness."""
        self.assertEqual(sanitize_input("hello!"), "hello")
        self.assertEqual(sanitize_input("who are you?"), "who are you")
        self.assertEqual(sanitize_input("decodelabs."), "decodelabs")
        self.assertEqual(sanitize_input("status??!!,,.."), "status")

    def test_empty_input(self):
        """Verifies that empty string or None handles safely and returns empty string."""
        self.assertEqual(sanitize_input(""), "")
        self.assertEqual(sanitize_input(None), "")

    def test_intent_registry_is_dictionary(self):
        """Verifies the core Project 1 requirement: intent lookup must use O(1) Hash Map / Dict."""
        self.assertIsInstance(INTENT_REGISTRY, dict)
        self.assertGreaterEqual(len(INTENT_REGISTRY), 15) # Ensures robust mapping coverage

    def test_greeting_intent_routing(self):
        """Verifies that greeting inputs route to the correct greeting message."""
        greeting_response = process_intent("hello")
        self.assertIn("Aegis", greeting_response)
        self.assertIn("deterministic", greeting_response)

    def test_dynamic_time_intent(self):
        """Verifies that the time query dynamically generates a response containing the current date."""
        current_year = str(datetime.now().year)
        time_response = process_intent("time")
        self.assertIn("The current system time is", time_response)
        self.assertIn(current_year, time_response)

    def test_fallback_unrecognized_intent(self):
        """Verifies that unknown intents safely fall back to the deterministic fallback message."""
        fallback_msg = process_intent("random gibberish that does not exist")
        self.assertEqual(fallback_msg, get_fallback())
        self.assertIn("Intent Unrecognized", fallback_msg)

    def test_exit_intent(self):
        """Verifies exit intents route to exit message correctly."""
        exit_msg = process_intent("exit")
        self.assertIn("Terminating cycle", exit_msg)

if __name__ == "__main__":
    unittest.main()
