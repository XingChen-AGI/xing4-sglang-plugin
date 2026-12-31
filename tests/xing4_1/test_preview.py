# SPDX-License-Identifier: Apache-2.0
"""No-GPU smoke tests for the Xing4.1-Preview compatibility module.

Run:  python -m pytest tests/xing4_1/test_preview.py -q

Covers entry-point discovery, native config registration, parser alias
registration and SGLang config loading.
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import pytest

import sglang_xing4_plugin.xing4_1.preview as xing4_1_preview
from sglang_xing4_plugin.xing4_1.config import (
    CANONICAL_ARCHITECTURE,
    PREVIEW_MODEL_TYPE,
    Xing4_1PreviewConfig,
)
from sglang_xing4_plugin.xing4_1.preview import (
    MODEL_TYPE,
    PARSER_ALIAS,
    PARSER_NAME,
)


@pytest.fixture(autouse=True)
def _register_plugin():
    xing4_1_preview.register()
    xing4_1_preview.register()  # idempotent


def test_entry_point_discoverable():
    eps = importlib.metadata.entry_points(group="sglang.srt.plugins")
    matches = [ep for ep in eps if ep.name == "xing4_1_preview"]
    assert matches, "entry point sglang.srt.plugins::xing4_1_preview not found"
    assert matches[0].value == "sglang_xing4_plugin.xing4_1.preview:register"


def test_config_registry_includes_xing4_1_preview():
    from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY

    assert MODEL_TYPE in _CONFIG_REGISTRY
    assert _CONFIG_REGISTRY[MODEL_TYPE] is Xing4_1PreviewConfig


def test_config_keeps_v3_2_architecture():
    config = Xing4_1PreviewConfig(
        model_type=MODEL_TYPE,
        architectures=[CANONICAL_ARCHITECTURE],
        num_hidden_layers=5,
        index_topk=2048,
    )

    assert config.model_type == PREVIEW_MODEL_TYPE
    assert config.architectures == [CANONICAL_ARCHITECTURE]


def test_autoconfig_loads_vendor_config_without_remote_code(tmp_path: Path):
    from transformers import AutoConfig

    Xing4_1PreviewConfig(
        model_type=MODEL_TYPE,
        architectures=[CANONICAL_ARCHITECTURE],
        num_hidden_layers=5,
        index_topk=2048,
    ).save_pretrained(tmp_path)

    loaded = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)

    assert isinstance(loaded, Xing4_1PreviewConfig)
    assert loaded.architectures == [CANONICAL_ARCHITECTURE]


def test_sglang_get_config_keeps_architecture(tmp_path: Path):
    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.hf_transformers.config import get_config

    Xing4_1PreviewConfig(
        model_type=MODEL_TYPE,
        architectures=[CANONICAL_ARCHITECTURE],
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=5,
        index_topk=2048,
    ).save_pretrained(tmp_path)

    loaded = get_config(str(tmp_path), trust_remote_code=False)

    assert loaded.architectures == [CANONICAL_ARCHITECTURE]
    assert is_deepseek_dsa(loaded) is True


def test_parser_aliases_registered():
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.function_call.parser_names import TOOL_CALL_PARSER_NAMES
    from sglang.srt.parser.reasoning_parser import ReasoningParser
    from sglang.srt.parser.reasoning_parser_names import REASONING_PARSER_NAMES

    for name in (PARSER_NAME, PARSER_ALIAS):
        assert name in ReasoningParser.DetectorMap
        assert name in FunctionCallParser.ToolCallParserEnum
        assert name in REASONING_PARSER_NAMES
        assert name in TOOL_CALL_PARSER_NAMES
        ReasoningParser.DetectorMap[name](stream_reasoning=True)
        FunctionCallParser.ToolCallParserEnum[name]()
