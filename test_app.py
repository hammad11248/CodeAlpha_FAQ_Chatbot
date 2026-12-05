"""End-to-end UI tests for the Streamlit FAQ Chatbot app using AppTest."""

import unittest

from streamlit.testing.v1 import AppTest


class TestStreamlitFAQApp(unittest.TestCase):
    """Verify HCI controls, chat flow, transparency toggle, and recovery UX."""

    def test_initial_render_shows_status_and_starter_chips(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "NovaPulse FAQ assistant")

        # Status metrics: Indexed FAQs, Active similarity threshold, Active category filter
        metric_labels = [m.label for m in at.metric]
        self.assertIn("Indexed FAQs", metric_labels)
        self.assertIn("Active similarity threshold", metric_labels)
        self.assertIn("Active category filter", metric_labels)

        # Sidebar controls
        self.assertEqual(at.sidebar.slider[0].label, "Similarity threshold")
        self.assertAlmostEqual(at.sidebar.slider[0].value, 0.22, places=2)
        self.assertEqual(at.sidebar.toggle[0].label, "Show match transparency")
        self.assertTrue(at.sidebar.toggle[0].value)

    def test_chat_input_matched_response_and_followups(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=30).run()
        at.chat_input[0].set_value("Where can I downlaod invocie & add VAT id?").run()
        self.assertFalse(at.exception)

        self.assertEqual(len(at.chat_message), 2)
        self.assertEqual(at.chat_message[0].avatar, "user")
        self.assertEqual(at.chat_message[1].avatar, "assistant")
        self.assertTrue(
            any("download" in md.value.lower() for md in at.chat_message[1].markdown)
        )

    def test_threshold_slider_triggers_fallback_recovery_and_clear_works(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=30).run()

        # Raise threshold so an out-of-domain or weak query falls back cleanly
        at.sidebar.slider[0].set_value(0.60).run()
        at.chat_input[0].set_value("How do I bake sourdough bread?").run()
        self.assertFalse(at.exception)

        # Fallback displays warning instead of dead end
        self.assertTrue(len(at.chat_message[1].warning) >= 1)

        # Clear conversation button resets chat messages back to starter view
        at.sidebar.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.chat_message), 0)

    def test_clicking_starter_chip_submits_question(self) -> None:
        at = AppTest.from_file("app.py", default_timeout=30).run()
        starter_buttons = [
            btn for btn in at.main.button if "create an account" in btn.label.lower()
        ]
        self.assertTrue(len(starter_buttons) >= 1)
        starter_buttons[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.chat_message), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
