"""Prompt rendering and tool-call handling for the Anthropic Messages routes.

Prompts use the same ChatML layout as /v1/chat/completions. Tools are described either by an engine
that renders its tokenizer chat template with tools (optional hook ``render_chat_with_tools``) or by a
compact deterministic instruction appended to the system prompt. Model output is read back with one
documented format only:

    <tool_call>{"name": "<tool name>", "arguments": {<JSON object>}}</tool_call>

Parsing is strict and all-or-nothing: anything that does not match exactly is returned as plain text.
"""

from dataclasses import dataclass, field
import json
import re
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
import uuid

from arc_runner.server.anthropic_schemas import ParsedRequest, ToolSpec, Turn

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
_CALL_PATTERN = re.compile(re.escape(TOOL_OPEN) + r"(.*?)" + re.escape(TOOL_CLOSE), re.DOTALL)
_JSON_CALL_PREFIX = '{"name"'
_JSON_CALL_PATTERN = re.compile(r'\{\s*"name"\s*:')
_JSON_ARRAY_CALL_PATTERN = re.compile(r'\[\s*\{\s*"name"\s*:')
_RAW_CONTROL_ESCAPES = {chr(10): chr(92) + 'n', chr(13): chr(92) + 'r', chr(9): chr(92) + 't'}
_THINK_PATTERN = re.compile(r"<think(?:ing)?\b[^>]*>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)


def strip_think(text: str) -> str:
    """Remove Qwen3 reasoning blocks from model output.

    Args:
        text: Complete or partial model output.

    Returns:
        str: Text with every ``<think...>...</think...>`` block removed.
    """
    return _THINK_PATTERN.sub("", text)


def new_message_id() -> str:
    """Return a fresh message id of the form msg_<24 hex>."""
    return f"msg_{uuid.uuid4().hex[:24]}"


def new_tool_id() -> str:
    """Return a fresh tool call id of the form toolu_<24 hex>."""
    return f"toolu_{uuid.uuid4().hex[:24]}"


@dataclass
class Segment:
    """One output segment: plain text or a validated tool call."""

    kind: str
    text: str = ""
    name: str = ""
    input: Dict[str, Any] = field(default_factory=dict)


def _tool_call_text(name: str, arguments: Dict[str, Any]) -> str:
    """Render a call in the documented format.

    Args:
        name: Tool name.
        arguments: Argument object.

    Returns:
        str: The tool_call block.
    """
    return f"{TOOL_OPEN}{json.dumps({'name': name, 'arguments': arguments}, ensure_ascii=False)}{TOOL_CLOSE}"


def _render_turn_text(turn: Turn, names: Dict[str, str]) -> str:
    """Render one turn's blocks as text.

    Args:
        turn: Conversation turn.
        names: Tool names by tool_use id, updated as tool_use blocks are seen.

    Returns:
        str: Text of the turn, empty when it holds nothing renderable.
    """
    parts: List[str] = []
    for block in turn.blocks:
        if block.kind == "text":
            parts.append(block.text)
        elif block.kind == "tool_use":
            names[block.tool_id] = block.name
            parts.append(_tool_call_text(block.name, block.input))
        elif block.kind == "tool_result":
            attrs = f" id={json.dumps(block.tool_id)}"
            if block.tool_id in names:
                attrs += f" name={json.dumps(names[block.tool_id])}"
            if block.is_error:
                attrs += ' is_error="true"'
            parts.append(f"<tool_response{attrs}>\n{block.content}\n</tool_response>")
    return "\n".join(parts)


def fold_trailing_system(system: str, turns: List[Turn]) -> Tuple[str, List[Turn]]:
    """Fold system turns that trail the last conversation turn into the leading system prompt.

    Claude Code appends an environment block as a final ``role: "system"`` turn. Rendering it in
    place puts it immediately before the assistant turn and buries the user's real message, so such
    trailing system turns are merged into the leading system prompt. A system turn that sits between
    conversation turns keeps its position.

    Args:
        system: Leading system prompt, empty for none.
        turns: Conversation turns.

    Returns:
        Tuple[str, List[Turn]]: The merged system prompt and the turns without trailing system ones.
    """
    trailing: List[str] = []
    end = len(turns)
    while end > 0 and turns[end - 1].role == "system":
        text = _render_turn_text(turns[end - 1], {})
        if text:
            trailing.append(text)
        end -= 1
    if not trailing:
        return system, turns
    merged = [system] if system else []
    merged.extend(reversed(trailing))
    return "\n\n".join(merged), turns[:end]


def render_chatml(system: str, turns: List[Turn]) -> str:
    """Render a conversation in the ChatML layout used by /v1/chat/completions.

    Args:
        system: System prompt, empty for none.
        turns: Conversation turns; a system turn between turns is rendered in place, while a
            trailing system turn is folded into the leading system prompt.

    Returns:
        str: Prompt ending with an open assistant turn.
    """
    system, turns = fold_trailing_system(system, turns)
    lines: List[str] = []
    if system:
        lines.append(f"<|im_start|>system\n{system}<|im_end|>")
    names: Dict[str, str] = {}
    for turn in turns:
        text = _render_turn_text(turn, names)
        if text:
            lines.append(f"<|im_start|>{turn.role}\n{text}<|im_end|>")
    lines.append("<|im_start|>assistant\n")
    return "\n".join(lines)


def render_tools_instruction(tools: List[ToolSpec]) -> str:
    """Render the deterministic tool instruction placed in the system prompt.

    Args:
        tools: Declared tools in request order.

    Returns:
        str: Instruction text; identical input gives identical text.
    """
    listing = "\n".join(
        json.dumps(
            {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        for tool in tools
    )
    return (
        "You can call tools. Available tools, one JSON object per line:\n"
        f"<tools>\n{listing}\n</tools>\n"
        'To call a tool reply with one block per call, exactly in this form: '
        f'{TOOL_OPEN}{{"name": "<tool name>", "arguments": {{<JSON object that follows the tool input_schema>}}}}{TOOL_CLOSE}\n'
        "Write nothing after the last block. If no tool is needed answer in plain text without any block. "
        "Tool results come back in <tool_response> blocks."
    )


def _chat_messages(system: str, turns: List[Turn]) -> List[Dict[str, str]]:
    """Render turns as role/content dicts for an engine chat template.

    Args:
        system: System prompt.
        turns: Conversation turns.

    Returns:
        List[Dict[str, str]]: Messages with tool calls and results rendered as text.
    """
    names: Dict[str, str] = {}
    messages: List[Dict[str, str]] = []
    system, turns = fold_trailing_system(system, turns)
    if system:
        messages.append({"role": "system", "content": system})
    for turn in turns:
        text = _render_turn_text(turn, names)
        if text:
            messages.append({"role": turn.role, "content": text})
    return messages


def build_tool_call_schema(tools: List[ToolSpec]) -> Optional[str]:
    """Build a JSON schema that constrains one tool call object to the declared tools.

    Constrained decoding makes a malformed call impossible for small models: the reply is one valid
    JSON object whose name is a declared tool and whose arguments follow that tool's input schema.

    Args:
        tools: Declared tools in request order.

    Returns:
        Optional[str]: JSON schema text, or None when no tools are declared.
    """
    if not tools:
        return None
    variants: List[Dict[str, Any]] = []
    for tool in tools:
        parameters = tool.input_schema if isinstance(tool.input_schema, dict) else {}
        parameters = dict(parameters) if parameters else {"type": "object"}
        parameters.setdefault("type", "object")
        variants.append({
            "type": "object",
            "properties": {
                "name": {"const": tool.name},
                "arguments": parameters,
            },
            "required": ["name", "arguments"],
        })
    item_schema = variants[0] if len(variants) == 1 else {"oneOf": variants}
    array_schema = {"type": "array", "minItems": 1, "items": item_schema}
    return json.dumps({"oneOf": [item_schema, array_schema]})


def template_messages(system: str, turns: List[Turn]) -> List[Dict[str, Any]]:
    """Build template-native chat messages: assistant tool_calls and role "tool" results.

    Models whose chat template supports tools were trained on the template's own message shape
    (assistant messages carrying ``tool_calls`` and ``tool`` role results), not on flattened text, so
    the template hook receives that shape directly. Tool results become one ``tool`` message each, in
    order, after any text of the same turn.

    Args:
        system: Leading system prompt.
        turns: Conversation turns.

    Returns:
        List[Dict[str, Any]]: Messages for the tokenizer chat template.
    """
    messages: List[Dict[str, Any]] = []
    system_text, turns = fold_trailing_system(system, turns)
    if system_text:
        messages.append({"role": "system", "content": system_text})
    for turn in turns:
        texts = [block.text for block in turn.blocks if block.kind == "text" and block.text]
        if turn.role == "assistant":
            calls = [block for block in turn.blocks if block.kind == "tool_use"]
            if calls:
                messages.append({
                    "role": "assistant",
                    "content": "\n".join(texts),
                    "tool_calls": [
                        {"type": "function", "function": {"name": block.name, "arguments": block.input}}
                        for block in calls
                    ],
                })
            elif texts:
                messages.append({"role": "assistant", "content": "\n".join(texts)})
            continue
        results = [block for block in turn.blocks if block.kind == "tool_result"]
        if results:
            if texts:
                messages.append({"role": turn.role, "content": "\n".join(texts)})
            for block in results:
                messages.append({"role": "tool", "content": block.content})
            continue
        if texts:
            messages.append({"role": turn.role, "content": "\n".join(texts)})
    return messages


def build_prompt(engine: Any, parsed: ParsedRequest) -> str:
    """Build the engine prompt for a validated request.

    Args:
        engine: Engine that will serve the request; may expose ``render_chat_with_tools(messages, tools)``
            returning the rendered prompt, or None when its chat template has no tool support.
        parsed: Validated request.

    Returns:
        str: Prompt text.
    """
    tools = [] if parsed.tool_choice_none else parsed.tools
    hook = getattr(engine, "render_chat_with_tools", None)
    if callable(hook):
        function_tools = [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
            for t in tools
        ]
        rendered = hook(template_messages(parsed.system, parsed.messages), function_tools)
        if rendered is not None:
            return str(rendered)
    system = parsed.system
    if tools:
        instruction = render_tools_instruction(tools)
        system = f"{system}\n\n{instruction}" if system else instruction
    return render_chatml(system, parsed.messages)


def _reject_constant(token: str) -> Any:
    """Refuse NaN and Infinity, which are not JSON.

    Args:
        token: The constant found by the decoder.

    Raises:
        ValueError: Always.
    """
    raise ValueError(f"non-JSON constant {token}")


def _load_call(body: str, names: Set[str]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Validate the JSON inside one tool_call block.

    Args:
        body: Text between the tags.
        names: Declared tool names.

    Returns:
        Optional[Tuple[str, Dict[str, Any]]]: (name, arguments) or None if anything is off.
    """
    candidate = body.strip()
    data: Any = None
    for attempt in (candidate, _escape_raw_control_chars(candidate)):
        try:
            data = json.loads(attempt, parse_constant=_reject_constant)
            break
        except (ValueError, RecursionError, OverflowError):
            continue
    else:
        for data, end in _lenient_load_candidates(candidate):
            if not candidate[end:].strip().strip("`").strip():
                break
        else:
            return None
    if not isinstance(data, dict) or set(data) != {"name", "arguments"}:
        return None
    name, arguments = data["name"], data["arguments"]
    if not isinstance(name, str) or name not in names or not isinstance(arguments, dict):
        return None
    return name, arguments


_STRING_END_FOLLOWERS = frozenset(",}]:")


def _is_json_string_end(text: str, start: int) -> bool:
    """Tell whether the next non-whitespace character can legally follow a closing JSON string quote.

    Args:
        text: Candidate JSON text.
        start: Index just past the quote under test.

    Returns:
        bool: True when the text ends or the next non-whitespace character is one of , } ] :.
    """
    index = start
    while index < len(text) and text[index] in " \t\r\n":
        index += 1
    return index >= len(text) or text[index] in _STRING_END_FOLLOWERS


def _escape_raw_control_chars(text: str) -> str:
    """Escape newlines, tabs and inner quote characters that appear inside JSON string literals.

    Models paste multi-line file content into a JSON string without escaping it, and Python content
    often carries raw double quotes (for example a triple-quoted docstring). Repairing those keeps
    such a call usable instead of showing the user a code block that was meant to be a tool call.
    A quote inside a string is treated as a closing quote only when the next non-whitespace
    character can legally follow one; otherwise it is escaped and the string continues.

    Args:
        text: Candidate JSON text.

    Returns:
        str: The same text with raw control characters and inner quotes inside strings escaped.
    """
    out: List[str] = []
    in_string = False
    escaped = False
    quote = chr(34)
    backslash = chr(92)
    for index, character in enumerate(text):
        if not in_string:
            if character == quote:
                in_string = True
            out.append(character)
            continue
        if escaped:
            out.append(character)
            escaped = False
            continue
        if character == backslash:
            out.append(character)
            escaped = True
            continue
        if character == quote:
            if _is_json_string_end(text, index + 1):
                in_string = False
                out.append(character)
            else:
                out.append(backslash + quote)
            continue
        if character in _RAW_CONTROL_ESCAPES:
            out.append(_RAW_CONTROL_ESCAPES[character])
            continue
        out.append(character)
    return "".join(out)


def _json_call_segments(text: str, names: Set[str]) -> Optional[List[Segment]]:
    """Read at most one bare or fenced JSON tool call out of the output.

    Smaller and instruction-tuned models often answer with the call object itself
    (``{"name": ..., "arguments": {...}}``) instead of the tag the prompt asks for. Accepting that
    shape keeps such an answer from being shown to the user as an unusable code block.

    Args:
        text: Complete model output with any thought block already removed.
        names: Names of the tools declared in the request.

    Returns:
        Optional[List[Segment]]: Text and tool_use segments in order, or None when the output holds
            no complete, well-shaped call for a declared tool.
    """
    decoder = json.JSONDecoder()
    index = 0
    while True:
        brace = text.find("{", index)
        if brace < 0:
            return None
        candidate = text[brace:].rstrip()
        while candidate.endswith("```"):
            candidate = candidate[:-3].rstrip()
        try:
            data, end = decoder.raw_decode(_escape_raw_control_chars(candidate))
        except (ValueError, RecursionError, OverflowError):
            for data, end in _lenient_load_candidates(candidate):
                if not candidate[end:].strip().strip("`").strip():
                    break
            else:
                index = brace + 1
                continue
        call = _load_call(json.dumps(data, ensure_ascii=False), names) if isinstance(data, dict) else None
        if call is None:
            index = brace + 1
            continue
        if candidate[end:].strip().strip("`").strip():
            return None
        segments: List[Segment] = []
        before = re.sub(r"```[A-Za-z]*\s*$", "", text[:brace])
        if before.strip():
            segments.append(Segment(kind="text", text=before))
        segments.append(Segment(kind="tool_use", name=call[0], input=call[1]))
        return segments


def _json_array_call_segments(text: str, names: Set[str]) -> Optional[List[Segment]]:
    """Read a JSON array of tool call objects out of the output (parallel calls).

    Constrained decoding for several calls in one turn returns an array of call objects; every item
    must be a valid call for a declared tool or the whole array is treated as plain text.

    Args:
        text: Complete model output with any thought block already removed.
        names: Names of the tools declared in the request.

    Returns:
        Optional[List[Segment]]: Text and tool_use segments in order, or None when the output holds
            no complete array whose items are all valid calls.
    """
    decoder = json.JSONDecoder()
    index = 0
    while True:
        bracket = text.find("[", index)
        if bracket < 0:
            return None
        candidate = text[bracket:].rstrip()
        while candidate.endswith("```"):
            candidate = candidate[:-3].rstrip()
        loaded: Optional[Tuple[Any, int]] = None
        try:
            data, end = decoder.raw_decode(_escape_raw_control_chars(candidate))
            loaded = (data, end)
        except (ValueError, RecursionError, OverflowError):
            for data, end in _lenient_load_candidates(candidate):
                if not candidate[end:].strip().strip("`").strip():
                    loaded = (data, end)
                    break
        if loaded is None:
            index = bracket + 1
            continue
        data, end = loaded
        if candidate[end:].strip().strip("`").strip() or not isinstance(data, list) or not data:
            index = bracket + 1
            continue
        segments: List[Segment] = []
        before = re.sub(r"```[A-Za-z]*\s*$", "", text[:bracket])
        if before.strip():
            segments.append(Segment(kind="text", text=before))
        valid = True
        for item in data:
            if not isinstance(item, dict):
                valid = False
                break
            call = _load_call(json.dumps(item, ensure_ascii=False), names)
            if call is None:
                valid = False
                break
            segments.append(Segment(kind="tool_use", name=call[0], input=call[1]))
        if not valid:
            index = bracket + 1
            continue
        return segments


def _open_json_call_index(buffer: str) -> int:
    """Return the start of a JSON tool call in text about to be emitted, or -1.

    Models pretty-print their calls, so the brace and ``"name"`` may be separated by whitespace;
    the call is held back until the stream ends because nothing in the stream says whether more
    text follows the closing brace.

    Args:
        buffer: Text that is about to be emitted.

    Returns:
        int: Index of the opening brace of a possible call (or of a partial such prefix at the
            end), else -1.
    """
    matches = [
        found.start()
        for found in (_JSON_CALL_PATTERN.search(buffer), _JSON_ARRAY_CALL_PATTERN.search(buffer))
        if found
    ]
    if matches:
        return min(matches)
    holds: List[int] = []
    last = buffer.rfind("{")
    if last >= 0 and buffer.find("}", last) < 0:
        remainder = buffer[last + 1 :].strip()
        if not remainder or (
            len(remainder) < len(_JSON_CALL_PREFIX) and _JSON_CALL_PREFIX[1:].startswith(remainder)
        ):
            holds.append(last)
    bracket = buffer.rfind("[")
    if bracket >= 0 and buffer.find("]", bracket) < 0:
        remainder = buffer[bracket + 1 :].lstrip()
        inner = remainder[1:].lstrip() if remainder.startswith("{") else None
        if not remainder or (
            inner is not None
            and (not inner or (len(inner) < len(_JSON_CALL_PREFIX) and _JSON_CALL_PREFIX[1:].startswith(inner)))
        ):
            holds.append(bracket)
    return min(holds) if holds else -1


def parse_tool_calls(text: str, tool_names: Set[str]) -> Optional[List[Segment]]:
    """Split model output into text and tool-call segments, or report that it holds no valid call.

    Args:
        text: Complete model output.
        tool_names: Names of the tools declared in the request.

    Returns:
        Optional[List[Segment]]: Segments in order, or None when the output must be treated as plain text
        (no tools declared, no tag, an unclosed or malformed block, an unknown tool, non-object arguments).
    """
    if not tool_names:
        return None
    text = strip_think(text)
    if TOOL_OPEN not in text:
        return _json_call_segments(text, tool_names) or _json_array_call_segments(text, tool_names)
    matches = list(_CALL_PATTERN.finditer(text))
    if not matches or text.count(TOOL_OPEN) != len(matches):
        return None
    segments: List[Segment] = []
    position = 0
    for match in matches:
        call = _load_call(match.group(1), tool_names)
        if call is None:
            return None
        before = text[position:match.start()]
        if before.strip():
            segments.append(Segment(kind="text", text=before))
        segments.append(Segment(kind="tool_use", name=call[0], input=call[1]))
        position = match.end()
    after = text[position:]
    if after.strip():
        segments.append(Segment(kind="text", text=after))
    return segments


_JSON_WS = " " + chr(9) + chr(13) + chr(10)
_BACKSLASH = chr(92)
_QUOTE = chr(34)
_LENIENT_LITERAL = re.compile(r"-?(?:0|[1-9][0-9]*)(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?|true|false|null")


class _LenientJSONError(Exception):
    """Internal failure of the lenient JSON reader."""


def _lenient_skip_ws(text: str, index: int) -> int:
    """Advance past JSON whitespace.

    Args:
        text: Candidate JSON text.
        index: Start index.

    Returns:
        int: First index that is not JSON whitespace.
    """
    while index < len(text) and text[index] in _JSON_WS:
        index += 1
    return index


def _lenient_string_body(body: str) -> Optional[str]:
    """Decode raw text between two quotes, escaping raw control characters and inner quotes.

    Args:
        body: Text between the opening and closing quote.

    Returns:
        Optional[str]: Decoded string value, or None when the escapes are not decodable.
    """
    out: List[str] = []
    escaped = False
    for character in body:
        if escaped:
            out.append(character)
            escaped = False
            continue
        if character == _BACKSLASH:
            out.append(character)
            escaped = True
            continue
        if character == _QUOTE:
            out.append(_BACKSLASH + _QUOTE)
            continue
        if character == chr(10):
            out.append(_BACKSLASH + "n")
            continue
        if character == chr(13):
            out.append(_BACKSLASH + "r")
            continue
        if character == chr(9):
            out.append(_BACKSLASH + "t")
            continue
        out.append(character)
    try:
        return json.loads(_QUOTE + "".join(out) + _QUOTE)
    except (ValueError, RecursionError):
        return None


def _lenient_strings(
    text: str, index: int, steps: List[int], allow_colon: bool = False
) -> Iterator[Tuple[str, int]]:
    """Yield candidate parses of a JSON string that may hold raw inner quotes.

    A quote ends the string only when the next non-whitespace character can legally follow it: the
    end of the text or a container separator. A colon can only follow a member key, so it is
    offered for keys alone; treating it as a value end made deeply nested ``{"a":`` bombs scan
    every inner quote in quadratic time.

    Args:
        text: Candidate JSON text.
        index: Index just past the opening quote.
        steps: Shared step budget; raises _LenientJSONError when exhausted.
        allow_colon: True when the string is an object key and may be followed by a colon.

    Yields:
        Tuple[str, int]: Decoded string value and the index just past the closing quote.
    """
    followers = ",}]:" if allow_colon else ",}]"
    position = index
    candidates = 0
    while True:
        quote_at = text.find(_QUOTE, position)
        if quote_at < 0:
            return
        steps[0] -= 1
        if steps[0] < 0:
            raise _LenientJSONError("step budget exhausted")
        backslashes = 0
        before = quote_at - 1
        while before >= index and text[before] == _BACKSLASH:
            backslashes += 1
            before -= 1
        if backslashes % 2 == 0:
            after = _lenient_skip_ws(text, quote_at + 1)
            if after >= len(text) or text[after] in followers:
                candidates += 1
                if candidates > 512:
                    return
                value = _lenient_string_body(text[index:quote_at])
                if value is not None:
                    yield value, quote_at + 1
        position = quote_at + 1


def _lenient_value(text: str, index: int, steps: List[int]) -> Iterator[Tuple[Any, int]]:
    """Yield candidate parses for a JSON value starting at index.

    Args:
        text: Candidate JSON text.
        index: Start index of the value.
        steps: Shared step budget.

    Yields:
        Tuple[Any, int]: Parsed value and the index just past it.
    """
    index = _lenient_skip_ws(text, index)
    if index >= len(text):
        return
    character = text[index]
    if character == _QUOTE:
        yield from _lenient_strings(text, index + 1, steps)
        return
    if character == "{":
        yield from _lenient_object(text, index + 1, steps)
        return
    if character == "[":
        yield from _lenient_array(text, index + 1, steps)
        return
    match = _LENIENT_LITERAL.match(text, index)
    if match:
        try:
            yield json.loads(match.group(0)), match.end()
        except ValueError:
            return


def _lenient_members(text: str, index: int, steps: List[int]) -> Iterator[Tuple[Dict[str, Any], int]]:
    """Yield parses of a member list that stops before a closing brace.

    Args:
        text: Candidate JSON text.
        index: Index of the first member key or the closing brace.
        steps: Shared step budget.

    Yields:
        Tuple[Dict[str, Any], int]: Parsed members and the index of the closing brace.
    """
    index = _lenient_skip_ws(text, index)
    if index < len(text) and text[index] == "}":
        yield {}, index
        return
    if index >= len(text) or text[index] != _QUOTE:
        return
    for key, key_end in _lenient_strings(text, index + 1, steps, allow_colon=True):
        colon = _lenient_skip_ws(text, key_end)
        if colon >= len(text) or text[colon] != ":":
            continue
        for value, value_end in _lenient_value(text, colon + 1, steps):
            after = _lenient_skip_ws(text, value_end)
            if after < len(text) and text[after] == ",":
                for rest, rest_end in _lenient_members(text, after + 1, steps):
                    merged: Dict[str, Any] = {key: value}
                    merged.update(rest)
                    yield merged, rest_end
            elif after < len(text) and text[after] == "}":
                yield {key: value}, after


def _lenient_object(text: str, index: int, steps: List[int]) -> Iterator[Tuple[Dict[str, Any], int]]:
    """Yield parses of one JSON object whose opening brace sits just before index.

    Args:
        text: Candidate JSON text.
        index: Index just past the opening brace.
        steps: Shared step budget.

    Yields:
        Tuple[Dict[str, Any], int]: Parsed object and the index just past the closing brace.
    """
    for members, close_at in _lenient_members(text, index, steps):
        yield members, close_at + 1


def _lenient_array(text: str, index: int, steps: List[int]) -> Iterator[Tuple[List[Any], int]]:
    """Yield parses of one JSON array whose opening bracket sits just before index.

    Args:
        text: Candidate JSON text.
        index: Index just past the opening bracket.
        steps: Shared step budget.

    Yields:
        Tuple[List[Any], int]: Parsed array and the index just past the closing bracket.
    """
    index = _lenient_skip_ws(text, index)
    if index < len(text) and text[index] == "]":
        yield [], index + 1
        return
    for value, value_end in _lenient_value(text, index, steps):
        after = _lenient_skip_ws(text, value_end)
        if after < len(text) and text[after] == ",":
            for rest, rest_end in _lenient_array(text, after + 1, steps):
                yield [value] + rest, rest_end
        elif after < len(text) and text[after] == "]":
            yield [value], after + 1


def _lenient_load_candidates(text: str, index: int = 0) -> Iterator[Tuple[Any, int]]:
    """Yield every lenient parse of a JSON value, in reader order.

    Args:
        text: Candidate JSON text.
        index: Start index of the value.

    Yields:
        Tuple[Any, int]: Parsed value and the index just past it.
    """
    if len(text) > 400000:
        return
    steps = [400000]
    try:
        yield from _lenient_value(text, index, steps)
    except (_LenientJSONError, RecursionError):
        return


def _lenient_load(text: str, index: int = 0) -> Optional[Tuple[Any, int]]:
    """Read one JSON value leniently, repairing raw quotes and raw control characters.

    Args:
        text: Candidate JSON text.
        index: Start index of the value.

    Returns:
        Optional[Tuple[Any, int]]: First parsed value and the index just past it, or None.
    """
    for value, end in _lenient_load_candidates(text, index):
        return value, end
    return None


def _json_closed(text: str) -> bool:
    """Tell whether a held fenced JSON call already holds one complete object.

    Args:
        text: Held text starting at the opening brace.

    Returns:
        bool: True when the object parses and nothing but fence characters follows it.
    """
    stripped = text.rstrip()
    if not stripped.endswith("}") and not stripped.endswith("```"):
        return False
    candidate = stripped
    while candidate.endswith("```"):
        candidate = candidate[:-3].rstrip()
    loaded = _lenient_load(candidate)
    if loaded is None:
        return False
    _, end = loaded
    return not candidate[end:].strip().strip("`").strip()


class StreamSegmenter:
    """Splits a token stream into text that is safe to emit now and a held tail that may be tool calls."""

    def __init__(self, enabled: bool) -> None:
        """Create a segmenter.

        Args:
            enabled: False passes every chunk through (no tools declared).
        """
        self._enabled = enabled
        self._pending = ""
        self._tail = ""
        self._in_call = False
        self._in_json_call = False
        self._call_complete = False

    @property
    def call_complete(self) -> bool:
        """True once a complete tool call block has arrived in the stream.

        Returns:
            bool: True after a closing </tool_call> tag or a balanced JSON call object.
        """
        return self._call_complete

    def feed(self, chunk: str) -> str:
        """Accept one chunk of model text.

        Args:
            chunk: Newly decoded text.

        Returns:
            str: Text that can be emitted immediately; a possible tag prefix at the end of the chunk is held back.
        """
        if not self._enabled:
            return chunk
        if self._in_json_call:
            self._tail += chunk
            if not self._call_complete and _json_closed(self._tail):
                self._call_complete = True
            return ""
        emitted = self._feed_tag(chunk)
        hold = _open_json_call_index(emitted + self._pending)
        if hold < 0:
            return emitted
        combined = emitted + self._pending
        self._pending = ""
        self._in_json_call = True
        self._tail += combined[hold:]
        if _json_closed(self._tail):
            self._call_complete = True
        return combined[:hold]

    def _feed_tag(self, chunk: str) -> str:
        """Hold back a partial tool tag at the end of the stream.

        Args:
            chunk: Newly decoded text.

        Returns:
            str: Text that can be emitted immediately.
        """
        if self._in_call:
            self._tail += chunk
            if TOOL_CLOSE in self._tail:
                self._call_complete = True
            return ""
        buffer = self._pending + chunk
        index = buffer.find(TOOL_OPEN)
        if index >= 0:
            self._in_call = True
            self._tail = buffer[index:]
            self._pending = ""
            if TOOL_CLOSE in self._tail:
                self._call_complete = True
            return buffer[:index]
        hold = 0
        for size in range(min(len(TOOL_OPEN) - 1, len(buffer)), 0, -1):
            if buffer.endswith(TOOL_OPEN[:size]):
                hold = size
                break
        self._pending = buffer[len(buffer) - hold:] if hold else ""
        return buffer[:len(buffer) - hold]

    def finish(self) -> Tuple[str, str]:
        """Close the stream.

        Returns:
            Tuple[str, str]: Held-back text that turned out not to be a tag, and the tail starting at the
            first tool_call tag ("" if none was seen).
        """
        flushed, self._pending = self._pending, ""
        return flushed, self._tail
