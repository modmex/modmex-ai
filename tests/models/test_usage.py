from modmex_ai import Usage


def test_usage_add_sums_token_fields_and_keeps_raw_items():
    usage = Usage(
        input_tokens=2,
        output_tokens=1,
        total_tokens=3,
        details={"raw": {"input_tokens": 2, "output_tokens": 1}},
    )

    returned = usage.add(Usage(
        input_tokens=3,
        output_tokens=4,
        total_tokens=7,
        cached_input_tokens=1,
        reasoning_output_tokens=2,
        details={"raw": {"input_tokens": 3, "output_tokens": 4}},
    ))

    assert returned is usage
    assert usage.input_tokens == 5
    assert usage.output_tokens == 5
    assert usage.total_tokens == 10
    assert usage.cached_input_tokens == 1
    assert usage.reasoning_output_tokens == 2
    assert usage.details["raw_items"] == [
        {"input_tokens": 3, "output_tokens": 4},
    ]


def test_usage_copy_returns_independent_value():
    usage = Usage(input_tokens=1, details={"raw": {"x": 1}})

    copied = usage.copy()
    copied.input_tokens = 2
    copied.details["raw"] = {"x": 2}

    assert usage.input_tokens == 1
    assert usage.details["raw"] == {"x": 1}


# --- 0.9: cache writes, audio and the model that answered -------------------

from modmex_ai import Agent, FakeModel, FallbackModel, Flow, ModelResponse, ToolCall, UsageCounts
from modmex_ai.providers.anthropic.mapper import _usage_from_payload as anthropic_usage
from modmex_ai.providers.bedrock.mapper import _usage as bedrock_usage
from modmex_ai.providers.openai.mapper import _usage_from_payload as openai_usage


def test_anthropic_cache_writes_are_their_own_count_inside_input():
    usage = anthropic_usage(
        {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 40, "output_tokens": 5}
    )
    assert (usage.input_tokens, usage.cached_input_tokens, usage.cache_write_input_tokens) == (150, 100, 40)


def test_bedrock_cache_writes_are_their_own_count():
    usage = bedrock_usage(
        {"inputTokens": 10, "cacheReadInputTokens": 100, "cacheWriteInputTokens": 40, "outputTokens": 5, "totalTokens": 155}
    )
    assert (usage.input_tokens, usage.cached_input_tokens, usage.cache_write_input_tokens) == (150, 100, 40)


def test_chat_audio_tokens_are_counted_apart():
    usage = openai_usage(
        {
            "usage": {
                "prompt_tokens": 30,
                "completion_tokens": 20,
                "prompt_tokens_details": {"audio_tokens": 25, "cached_tokens": 0},
                "completion_tokens_details": {"audio_tokens": 15, "reasoning_tokens": 0},
            }
        }
    )
    assert (usage.audio_input_tokens, usage.audio_output_tokens) == (25, 15)


def _answer(text, provider, model, tokens):
    return ModelResponse(
        output_text=text, provider=provider, model=model, usage=Usage(input_tokens=tokens, output_tokens=1, total_tokens=tokens + 1)
    )


class _Down(FakeModel):
    def complete(self, request):
        raise ConnectionError("down")


def test_a_run_splits_its_usage_by_the_model_that_answered():
    model = FallbackModel([_Down([]), FakeModel([_answer("hi", "anthropic", "claude-sonnet-5-5", 10)])])
    result = Agent(name="a", instructions="Help.", model=model).run("hello")

    assert result.usage.input_tokens == 10
    assert result.usage.by_model == {
        "anthropic:claude-sonnet-5-5": UsageCounts(input_tokens=10, output_tokens=1, total_tokens=11)
    }


def test_a_flow_adds_up_every_agents_split():
    second = Agent(name="second", instructions="Finish.", model=FakeModel([_answer("done", "openai", "gpt-5.6-terra", 7)]))
    first = Agent(
        name="first",
        instructions="Route.",
        handoffs=["second"],
        model=FakeModel([
            ModelResponse(
                tool_calls=[ToolCall(tool_call_id="h1", name="transfer_to_second", arguments={})],
                provider="anthropic",
                model="claude-sonnet-5-5",
                usage=Usage(input_tokens=4, total_tokens=4),
            )
        ]),
    )
    result = Flow(name="f", entrypoint=first, agents=[second]).run("go")

    assert result.output == "done"
    assert {key: part.input_tokens for key, part in result.usage.by_model.items()} == {
        "anthropic:claude-sonnet-5-5": 4,
        "openai:gpt-5.6-terra": 7,
    }


def test_add_merges_splits_and_copy_keeps_them_apart():
    total = Usage()
    total.add(Usage(input_tokens=2), model="openai:a")
    total.add(Usage(input_tokens=3), model="openai:a")
    total.add(Usage(input_tokens=0), model="openai:empty")  # nothing used: no entry
    copied = total.copy()
    copied.by_model["openai:a"].input_tokens = 99

    assert total.by_model == {"openai:a": UsageCounts(input_tokens=5)}
    assert copied.input_tokens == 5


def test_usage_saved_before_the_new_fields_still_loads():
    usage = Usage(**{"input_tokens": 3, "output_tokens": 1, "total_tokens": 4, "cached_input_tokens": 0,
                     "reasoning_output_tokens": 0, "details": {}})
    assert usage.cache_write_input_tokens == 0 and usage.by_model == {}
