"""Standalone MCP tool-calling agent.

Replaces hud.agents.openai_chat_generic.GenericOpenAIChatAgent with a
self-contained implementation that speaks directly to an MCP server
and drives an OpenAI-compatible chat-completion endpoint.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageToolCall

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .console import Console
from .types import Task, Trace

logger = logging.getLogger(__name__)
console = Console(logger)


class MCPAgent:
    """Agent that connects to an MCP server and runs a tool-calling loop.

    Parameters
    ----------
    openai_client:
        An ``AsyncOpenAI`` instance pointed at the inference server (e.g. vLLM).
    model_name:
        Model identifier understood by the server (may include a LoRA adapter
        suffix).
    allowed_tools:
        If provided, only MCP tools whose names appear in this list will be
        exposed to the model.  ``None`` means *all* tools.
    append_setup_output:
        When ``True`` the output of the setup tool is prepended to the
        conversation as a system/user message so the model can see it.
    system_prompt:
        Default system prompt.  Overridden by ``task.system_prompt`` when
        present.
    verbose:
        Emit extra logging to the console.
    completion_kwargs:
        Extra keyword arguments forwarded to
        ``openai_client.chat.completions.create`` (e.g. ``temperature``,
        ``max_tokens``, ``tool_choice``).
    """

    def __init__(
        self,
        openai_client: AsyncOpenAI,
        model_name: str,
        *,
        allowed_tools: list[str] | None = None,
        append_setup_output: bool = False,
        system_prompt: str = "You are an expert agent. Complete the task efficiently.",
        verbose: bool = False,
        completion_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._client = openai_client
        self._model = model_name
        self._allowed_tools = allowed_tools
        self._append_setup_output = append_setup_output
        self._default_system_prompt = system_prompt
        self._verbose = verbose
        self._completion_kwargs = completion_kwargs or {}

        # Populated after a run
        self._tool_schemas: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, task: Task, max_steps: int = 5) -> Trace:
        """Execute *task* with up to *max_steps* tool-calling iterations.

        Returns a ``Trace`` containing the full message history, the reward
        obtained from the evaluate tool, and the tool schemas that were
        available.
        """
        if not task.mcp_config:
            return Trace(
                isError=True,
                content="Task has no mcp_config",
                task=task,
            )

        try:
            return await self._run_with_mcp(task, max_steps)
        except Exception as exc:
            console.error(f"[MCPAgent] Run failed: {exc}")
            if self._verbose:
                import traceback
                console.error(traceback.format_exc())
            return Trace(isError=True, content=str(exc), task=task)

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Return the OpenAI-format tool schemas from the last run."""
        return self._tool_schemas

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _run_with_mcp(self, task: Task, max_steps: int) -> Trace:
        """Core logic: start MCP server, run loop, tear down."""
        server_params = self._build_server_params(task.mcp_config)

        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # Discover tools
                tools_result = await session.list_tools()
                mcp_tools = tools_result.tools

                # Filter tools if allowed_tools is set
                if self._allowed_tools is not None:
                    allowed = set(self._allowed_tools)
                    mcp_tools = [t for t in mcp_tools if t.name in allowed]

                # Build OpenAI-format tool schemas
                openai_tools = self._mcp_tools_to_openai(mcp_tools)
                self._tool_schemas = openai_tools

                if self._verbose:
                    tool_names = [t.name for t in mcp_tools]
                    console.info(f"[MCPAgent] Available tools: {tool_names}")

                # ---- Setup tool ----
                setup_output: str | None = None
                if task.setup_tool:
                    setup_output = await self._call_mcp_tool(
                        session,
                        task.setup_tool["name"],
                        task.setup_tool.get("arguments", {}),
                    )
                    if self._verbose:
                        console.info(f"[MCPAgent] Setup output: {setup_output[:200] if setup_output else 'None'}")

                # ---- Build initial messages ----
                messages = self._build_initial_messages(task, setup_output)

                # ---- Multi-step tool-calling loop ----
                for step in range(max_steps):
                    if self._verbose:
                        console.info(f"[MCPAgent] Step {step + 1}/{max_steps}")

                    # Request a completion
                    try:
                        response = await self._client.chat.completions.create(
                            model=self._model,
                            messages=messages,
                            tools=openai_tools if openai_tools else None,
                            **self._completion_kwargs,
                        )
                    except Exception as exc:
                        console.error(f"[MCPAgent] Completion failed at step {step + 1}: {exc}")
                        return Trace(
                            isError=True,
                            content=f"Completion error: {exc}",
                            task=task,
                            messages=messages,
                        )

                    choice = response.choices[0]
                    assistant_msg = choice.message

                    # Append the assistant message to history
                    messages.append(self._assistant_message_to_dict(assistant_msg))

                    # If there are no tool calls, the model is done
                    if not assistant_msg.tool_calls:
                        if self._verbose:
                            console.info("[MCPAgent] No tool calls -- ending loop")
                        break

                    # Process each tool call
                    for tool_call in assistant_msg.tool_calls:
                        tool_name = tool_call.function.name
                        try:
                            tool_args = json.loads(tool_call.function.arguments)
                        except json.JSONDecodeError:
                            tool_args = {}

                        if self._verbose:
                            console.info(f"[MCPAgent] Calling tool: {tool_name}({tool_args})")

                        # Call the tool via MCP
                        tool_output = await self._call_mcp_tool(session, tool_name, tool_args)

                        if self._verbose:
                            preview = (tool_output or "")[:200]
                            console.info(f"[MCPAgent] Tool result: {preview}")

                        # Build the tool result message (may include images)
                        tool_result_msg = self._build_tool_result_message(
                            session, tool_call, tool_output
                        )
                        messages.append(tool_result_msg)

                    # If we finished due to stop reason, break
                    if choice.finish_reason == "stop":
                        break

                # ---- Evaluate ----
                reward = 0.0
                if task.evaluate_tool:
                    reward = await self._run_evaluate(session, task.evaluate_tool)
                    if self._verbose:
                        console.info(f"[MCPAgent] Reward: {reward}")

                return Trace(
                    isError=False,
                    content=self._extract_last_text(messages),
                    task=task,
                    reward=reward,
                    messages=messages,
                    info={"tool_spec": openai_tools},
                )

    # ------------------------------------------------------------------
    # MCP helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_server_params(mcp_config: dict[str, Any] | None) -> StdioServerParameters:
        """Convert task mcp_config dict to StdioServerParameters."""
        if not mcp_config:
            raise ValueError("mcp_config is required")

        # mcp_config has a single key (e.g. "local") whose value contains
        # command / args / env.
        config_key = next(iter(mcp_config))
        cfg = mcp_config[config_key]
        return StdioServerParameters(
            command=cfg["command"],
            args=cfg.get("args", []),
            env=cfg.get("env"),
        )

    @staticmethod
    async def _call_mcp_tool(
        session: ClientSession,
        name: str,
        arguments: dict[str, Any],
    ) -> str:
        """Call an MCP tool and return its text output.

        Image content items are returned as base64 data-URIs so they can be
        embedded in subsequent messages.
        """
        result = await session.call_tool(name, arguments)
        parts: list[str] = []
        for item in result.content:
            if item.type == "text":
                parts.append(item.text)
            elif item.type == "image":
                # Return a placeholder; images are handled separately in
                # _build_tool_result_message.
                parts.append(f"[image: {item.mimeType}]")
            else:
                parts.append(str(item))
        return "\n".join(parts)

    @staticmethod
    async def _call_mcp_tool_raw(
        session: ClientSession,
        name: str,
        arguments: dict[str, Any],
    ) -> Any:
        """Call an MCP tool and return the raw result object."""
        return await session.call_tool(name, arguments)

    async def _run_evaluate(
        self,
        session: ClientSession,
        evaluate_tool: dict[str, Any],
    ) -> float:
        """Invoke the evaluate tool and parse the reward from the result."""
        try:
            result = await self._call_mcp_tool_raw(
                session,
                evaluate_tool["name"],
                evaluate_tool.get("arguments", {}),
            )
        except Exception as exc:
            console.error(f"[MCPAgent] Evaluate tool failed: {exc}")
            return 0.0

        # Try to extract a numeric reward from the result content.
        for item in result.content:
            if item.type != "text":
                continue
            text = item.text.strip()

            # Attempt JSON parse first (e.g. {"score": 0.5} or {"reward": 1.0})
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    for key in ("reward", "score", "value", "result"):
                        if key in data:
                            return float(data[key])
                    # If dict but no known key, try first numeric value
                    for v in data.values():
                        try:
                            return float(v)
                        except (TypeError, ValueError):
                            continue
                elif isinstance(data, (int, float)):
                    return float(data)
            except (json.JSONDecodeError, ValueError):
                pass

            # Fall back to direct numeric parse
            try:
                return float(text)
            except ValueError:
                pass

        console.warning("[MCPAgent] Could not parse reward from evaluate tool output")
        return 0.0

    # ------------------------------------------------------------------
    # Message helpers
    # ------------------------------------------------------------------

    def _build_initial_messages(
        self,
        task: Task,
        setup_output: str | None,
    ) -> list[dict[str, Any]]:
        """Construct the initial message list for the conversation."""
        messages: list[dict[str, Any]] = []

        # System prompt (task-level overrides default)
        system_prompt = task.system_prompt or self._default_system_prompt
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # Optionally prepend setup output so the model can see it
        if self._append_setup_output and setup_output:
            messages.append({
                "role": "user",
                "content": f"[Setup output]\n{setup_output}",
            })

        # Main user prompt
        if task.prompt:
            messages.append({"role": "user", "content": task.prompt})

        return messages

    @staticmethod
    def _assistant_message_to_dict(msg: Any) -> dict[str, Any]:
        """Convert an OpenAI ChatCompletionMessage to a plain dict."""
        d: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
        }
        if msg.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        return d

    @staticmethod
    def _build_tool_result_message(
        session: Any,
        tool_call: ChatCompletionMessageToolCall,
        text_output: str,
    ) -> dict[str, Any]:
        """Build a tool-result message for the conversation history.

        For simple text results this is a plain ``tool`` message.  If the MCP
        result contained images they have already been serialised to
        ``[image: ...]`` placeholders in *text_output* by ``_call_mcp_tool``.
        """
        return {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": text_output or "",
        }

    @staticmethod
    def _extract_last_text(messages: list[dict[str, Any]]) -> str:
        """Return the text content of the last assistant message, if any."""
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                content = msg.get("content", "")
                if content:
                    return content
        return ""

    # ------------------------------------------------------------------
    # Tool schema conversion
    # ------------------------------------------------------------------

    @staticmethod
    def _mcp_tools_to_openai(mcp_tools: list[Any]) -> list[dict[str, Any]]:
        """Convert a list of MCP tool objects to OpenAI function-call format."""
        schemas: list[dict[str, Any]] = []
        for tool in mcp_tools:
            schemas.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.inputSchema or {"type": "object", "properties": {}},
                },
            })
        return schemas
