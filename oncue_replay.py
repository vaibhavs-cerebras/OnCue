"""Deterministic search and fetch replay for the OnCue web benchmark.

The search lead is normalized from the official AMD result. The fetch text
is a short excerpt of the AMD product specification verified on 2026-11-27.
The benchmark reads these fixtures in memory and makes no network calls.
"""

import re


_SOURCE_URL = (
    "https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/"
    "amd-radeon-rx-6700-xt.html"
)
_SOURCE_TITLE = "Radeon RX 6700 XT Graphics Card | AMD"
_TOOL_ORDER = ("web_search", "web_fetch")
_CARD_PATTERN = re.compile(r"(?<!\d)6700[\s-]*xt\b", re.IGNORECASE)
_BANDWIDTH_PATTERN = re.compile(
    r"(?<![\d.,])384(?:\.0+)?\s*(?:GB\s*/\s*s|gigabytes\s+per\s+second)\b",
    re.IGNORECASE,
)
_URL_PATTERN = re.compile(r'https?://[^\s<>\[\]()"\x60]+')


def _tool_schema(name: str, description: str, key: str, field_description: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": field_description},
                },
                "required": [key],
                "additionalProperties": False,
            },
        },
    }


class Replay:
    """One independent benchmark scenario and its validated tool trace."""

    prompt = (
        "Use web search to find AMD's official Radeon RX 6700 XT product page. "
        "Then open the result to check the Memory Bandwidth specification. "
        "Give the listed bandwidth in GB/s and cite the full page URL."
    )

    def __init__(self) -> None:
        self.tools = [
            _tool_schema(
                "web_search",
                "Search the public web. Results are leads. Fetch a result URL to read the source.",
                "query",
                "Search words for the source.",
            ),
            _tool_schema(
                "web_fetch",
                "Read the text of a page found by web_search.",
                "url",
                "Copy the full URL of the search result.",
            ),
        ]
        self.trace: list[dict] = []

    def execute(self, name: str, arguments: dict) -> dict:
        position = len(self.trace)
        if position >= len(_TOOL_ORDER):
            raise ValueError("The replay has already completed both tool calls.")
        expected = _TOOL_ORDER[position]
        if name != expected:
            raise ValueError(f"Expected {expected} next, received {name}.")

        key = "query" if name == "web_search" else "url"
        if not isinstance(arguments, dict) or set(arguments) != {key}:
            raise ValueError(f"{name} requires exactly one argument named {key}.")
        value = arguments[key]
        if not isinstance(value, str) or not value or len(value) > 512:
            raise ValueError(f"{name} requires a nonempty string of at most 512 characters.")
        value = value.strip()
        if not value or any(ord(character) < 32 for character in value):
            raise ValueError(f"{name} received an empty value or a control character.")

        if name == "web_search":
            if not _CARD_PATTERN.search(value):
                raise ValueError("The search query must identify the RX 6700 XT.")
            result = {
                "results": [
                    {
                        "title": _SOURCE_TITLE,
                        "url": _SOURCE_URL,
                        "snippet": "Official AMD product page with memory specifications.",
                    },
                ],
            }
        else:
            if value != _SOURCE_URL:
                raise ValueError("Fetch must use the exact URL returned by search.")
            result = {
                "title": _SOURCE_TITLE,
                "url": _SOURCE_URL,
                "text": "Memory Bandwidth\nUp to 384 GB/s",
            }

        self.trace.append({"name": name, "arguments": {key: value}})
        return result

    def verify(self, answer: str) -> None:
        if tuple(call["name"] for call in self.trace) != _TOOL_ORDER:
            raise ValueError("The answer must follow a successful search and fetch.")
        if not isinstance(answer, str) or not _BANDWIDTH_PATTERN.search(answer):
            raise ValueError("The answer must cite the fetched bandwidth of 384 GB/s.")
        cited_urls = {match.rstrip(".,;:!?") for match in _URL_PATTERN.findall(answer)}
        if _SOURCE_URL not in cited_urls:
            raise ValueError("The answer must cite the exact AMD source URL returned by fetch.")
