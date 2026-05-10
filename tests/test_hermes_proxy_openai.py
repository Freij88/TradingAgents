import unittest
from unittest.mock import patch

from tradingagents.llm_clients.openai_client import (
    OpenAIClient,
    _is_local_hermes_proxy,
    _supports_reasoning_effort,
)


class TestHermesProxyOpenAI(unittest.TestCase):
    def test_detects_local_hermes_proxy_urls(self):
        self.assertTrue(_is_local_hermes_proxy("http://127.0.0.1:8642/v1"))
        self.assertTrue(_is_local_hermes_proxy("http://localhost:8642/v1"))
        self.assertTrue(_is_local_hermes_proxy("http://localhost:8642"))
        self.assertFalse(_is_local_hermes_proxy("https://api.openai.com/v1"))
        self.assertFalse(_is_local_hermes_proxy("http://127.0.0.1:11434/v1"))

    @patch("tradingagents.llm_clients.openai_client.NormalizedChatOpenAI")
    @patch("tradingagents.llm_clients.openai_client._load_hermes_api_server_key")
    @patch.dict("os.environ", {}, clear=True)
    def test_openai_client_uses_hermes_api_server_key_for_local_proxy(
        self,
        mock_load_hermes_key,
        mock_chat,
    ):
        mock_load_hermes_key.return_value = "hermes-api-server-key"

        client = OpenAIClient(
            "gpt-5.4-mini",
            base_url="http://127.0.0.1:8642/v1",
            provider="openai",
        )
        client.get_llm()

        call_kwargs = mock_chat.call_args[1]
        self.assertEqual(call_kwargs.get("api_key"), "hermes-api-server-key")
        self.assertEqual(call_kwargs.get("base_url"), "http://127.0.0.1:8642/v1")
        self.assertNotIn("use_responses_api", call_kwargs)
        mock_load_hermes_key.assert_called_once()

    @patch("tradingagents.llm_clients.openai_client.NormalizedChatOpenAI")
    @patch("tradingagents.llm_clients.openai_client._load_hermes_api_server_key")
    @patch.dict("os.environ", {}, clear=True)
    def test_openai_client_does_not_use_hermes_key_for_normal_openai_endpoint(
        self,
        mock_load_hermes_key,
        mock_chat,
    ):
        client = OpenAIClient(
            "gpt-5.4-mini",
            base_url="https://api.openai.com/v1",
            provider="openai",
        )
        client.get_llm()

        call_kwargs = mock_chat.call_args[1]
        self.assertNotIn("api_key", call_kwargs)
        mock_load_hermes_key.assert_not_called()

    @patch("tradingagents.llm_clients.openai_client.NormalizedChatOpenAI")
    @patch.dict("os.environ", {}, clear=True)
    def test_reasoning_effort_is_omitted_for_gpt41_family(self, mock_chat):
        client = OpenAIClient(
            "gpt-4.1",
            base_url="http://127.0.0.1:8642/v1",
            provider="openai",
            reasoning_effort="medium",
        )
        client.get_llm()

        call_kwargs = mock_chat.call_args[1]
        self.assertNotIn("reasoning_effort", call_kwargs)

    def test_supports_reasoning_effort_only_for_reasoning_families(self):
        self.assertTrue(_supports_reasoning_effort("gpt-5.4-mini"))
        self.assertTrue(_supports_reasoning_effort("o4-mini"))
        self.assertFalse(_supports_reasoning_effort("gpt-4.1"))


if __name__ == "__main__":
    unittest.main()
