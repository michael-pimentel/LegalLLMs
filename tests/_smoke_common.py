from __future__ import annotations

from providers.base import BaseLLMProvider, ToolSpec

WEATHER_TOOL = ToolSpec(
    name="get_weather",
    description="Get the current weather for a city",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
)


def assert_forces_tool_call(provider: BaseLLMProvider, label: str) -> None:
    """Forces a tool call and asserts the response actually contains one —
    a model can claim function-calling support in its docs and still ignore
    the tools list, so this must be checked live rather than assumed."""
    messages = [{
        "role": "user",
        "content": "What is the weather in Boston? You must use the get_weather tool to answer — do not answer from memory.",
    }]
    response = provider.complete(messages, tools=[WEATHER_TOOL])

    if not response.tool_calls:
        raise AssertionError(
            f"[FAIL] {label}: model '{provider.model}' returned no tool_calls — it may not "
            f"actually support function calling on this endpoint despite documentation. "
            f"Got text instead: {response.text!r}"
        )

    call = response.tool_calls[0]
    if call.name != "get_weather":
        raise AssertionError(f"[FAIL] {label}: expected a call to 'get_weather', got {call.name!r}")
    if "city" not in call.arguments:
        raise AssertionError(f"[FAIL] {label}: tool call arguments missing 'city': {call.arguments!r}")

    print(f"[PASS] {label}: model={provider.model} tool_call={call.name} arguments={call.arguments}")
