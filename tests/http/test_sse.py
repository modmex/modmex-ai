import asyncio

from modmex_ai.http import parse_sse_lines
from modmex_ai.http.sse import parse_sse_lines_async


def test_parse_sse_lines_yields_json_events():
    events = list(parse_sse_lines([
        'data: {"type":"delta"}\n',
        "\n",
        "data: [DONE]\n",
        "\n",
    ]))

    assert events == [{"type": "delta"}]


def test_parse_sse_lines_flushes_final_event_without_done():
    events = list(parse_sse_lines([
        'data: {"type":"delta"}\n',
        "\n",
    ]))

    assert events == [{"type": "delta"}]


def test_a_character_split_between_two_chunks_is_read_whole():
    body = 'data: {"text": "Laredo — Dallas, mañana"}\n\n'.encode("utf-8")
    cut = body.index("—".encode("utf-8")) + 1

    async def achunks():
        yield body[:cut]
        yield body[cut:]

    async def collect():
        return [event async for event in parse_sse_lines_async(achunks())]

    expected = [{"text": "Laredo — Dallas, mañana"}]
    assert list(parse_sse_lines([body[:cut], body[cut:]])) == expected
    assert asyncio.run(collect()) == expected
