# SPDX-License-Identifier: Apache-2.0
"""Helpers to register Xing4 configs, models and parsers with SGLang."""

from __future__ import annotations

from collections.abc import Iterable


def register_config(model_type: str, config_cls: type) -> None:
    """Register a config class with SGLang and HuggingFace ``AutoConfig``.

    SGLang's ``HfModelConfigParser`` calls ``AutoConfig.from_pretrained``
    before consulting its own ``_CONFIG_REGISTRY``. Registering with both lets
    vendor ``model_type`` values load without remote code and keeps SGLang's
    registry reload path consistent.
    """
    from transformers import AutoConfig

    from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY

    _CONFIG_REGISTRY[model_type] = config_cls
    AutoConfig.register(model_type, config_cls, exist_ok=True)


def register_model_package(package_name: str, *, overwrite: bool = False) -> None:
    """Register a vendored model package with SGLang's ``ModelRegistry``.

    ``strict=True`` makes a broken vendored import fail loudly at load time
    instead of silently leaving the architecture unregistered.
    """
    from sglang.srt.models.registry import ModelRegistry

    ModelRegistry.register(package_name, overwrite=overwrite, strict=True)


def register_parser_names(
    names: Iterable[str],
    reasoning_cls: type,
    tool_cls: type,
    *,
    overwrite: bool = False,
) -> None:
    """Register Xing4 parser names in SGLang's detector maps and CLI choices.

    By default existing entries are preserved, so an in-tree parser keeps
    precedence when only a version-specific alias is being added. Pass
    ``overwrite=True`` when an entry point owns the name.
    """
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    for name in names:
        if overwrite or name not in ReasoningParser.DetectorMap:
            ReasoningParser.DetectorMap[name] = reasoning_cls
        if overwrite or name not in FunctionCallParser.ToolCallParserEnum:
            FunctionCallParser.ToolCallParserEnum[name] = tool_cls

    _extend_cli_parser_choices(names)


def _extend_cli_parser_choices(names: Iterable[str]) -> None:
    """Add names to the dependency-free CLI choice lists used by server_args."""
    try:
        from sglang.srt.function_call.parser_names import TOOL_CALL_PARSER_NAMES
        from sglang.srt.parser.reasoning_parser_names import REASONING_PARSER_NAMES
    except ImportError:
        # Older SGLang builds do not restrict parser names through these lists.
        return

    for name in names:
        if name not in REASONING_PARSER_NAMES:
            REASONING_PARSER_NAMES.append(name)
        if name not in TOOL_CALL_PARSER_NAMES:
            TOOL_CALL_PARSER_NAMES.append(name)
