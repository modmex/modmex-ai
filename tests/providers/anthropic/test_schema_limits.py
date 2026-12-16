import pytest

from modmex_ai import Message
from modmex_ai.errors import ProviderError
from modmex_ai.models import ModelRequest
from modmex_ai.providers.anthropic import AnthropicMessagesModel
from modmex_ai.providers.anthropic.mapper import OUTPUT_SCHEMA_PROMPT, to_messages_payload

READ = {
    "type": "object",
    "required": [],
    "properties": {name: {"type": ["string", "null"]} for name in ("value", "quote", "unsure")},
}


def draft(uses):
    return {
        "type": "object",
        "required": [f"field_{index}" for index in range(uses)],
        "properties": {f"field_{index}": {"$ref": "#/$defs/Read"} for index in range(uses)},
        "$defs": {"Read": READ},
    }


def request(**options):
    messages = [
        Message(role="system", content="Read the order."),
        Message(role="user", content="Gary to Dallas"),
    ]
    return ModelRequest(messages=messages, **options)


def tool(name, fields):
    properties = {f"option_{index}": {"type": "string"} for index in range(fields)}
    parameters = {"type": "object", "required": [], "properties": properties}
    return {"name": name, "description": name, "parameters": parameters}


def test_a_schema_within_the_limits_is_compiled():
    payload = to_messages_payload(request(output_schema=draft(5)), "claude-x")
    assert payload["output_config"]["format"]["type"] == "json_schema"
    assert payload["system"] == "Read the order."


def test_a_definition_counts_each_time_it_is_used_and_past_the_limit_the_schema_is_told():
    payload = to_messages_payload(request(output_schema=draft(6)), "claude-x")
    assert "output_config" not in payload
    assert payload["system"].startswith("Read the order.\n\n" + OUTPUT_SCHEMA_PROMPT)
    assert '"field_5"' in payload["system"]


def test_a_recursive_schema_is_measured_once():
    node = {"type": "object", "required": [], "properties": {"next": {"$ref": "#/$defs/Node"}}}
    schema = {**node, "$defs": {"Node": node}}
    assert "output_config" in to_messages_payload(request(output_schema=schema), "claude-x")


def test_tools_share_the_limit_between_them_and_with_the_output():
    few = [tool("a", 12), tool("b", 12)]
    payload = to_messages_payload(request(tools=few), "claude-x")
    assert all(item["strict"] for item in payload["tools"])
    for options in ({"tools": [*few, tool("c", 1)]}, {"tools": few, "output_schema": draft(1)}):
        payload = to_messages_payload(request(**options), "claude-x")
        assert all("strict" not in item for item in payload["tools"])


def read(text, schema):
    model = AnthropicMessagesModel("claude-x", api_key="test")
    payload = to_messages_payload(request(output_schema=schema), "claude-x")
    body = {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}
    return model._parse(body, headers={}, status_code=200, payload=payload).output_text


def test_a_told_answer_is_taken_out_of_the_fence_or_the_words_around_it():
    nested = '{"a": {"b": "x } y"}}'
    for text in (nested, f"```json\n{nested}\n```", f"Here {{it}} is:\n\n{nested}\n\nOne stop."):
        assert read(text, draft(6)) == nested


def test_a_compiled_answer_is_left_as_it_came():
    assert read("```json\n{}\n```", draft(1)) == "```json\n{}\n```"


def test_a_told_answer_without_an_object_is_an_error_so_a_fallback_can_answer():
    for text in ("I could not read it.", '{"a": "cut'):
        with pytest.raises(ProviderError, match="without the JSON object"):
            read(text, draft(6))
