# SPDX-License-Identifier: Apache-2.0
"""No-GPU smoke tests for the Xing4.1-Flash compatibility module.

Run:  python -m pytest tests/xing4_1/test_flash.py -q

Covers entry-point discovery, native config registration, architecture
normalization, shared-indexer field preservation, parser alias registration
and SGLang config loading.
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import pytest

import sglang_xing4_plugin.xing4_1.flash as xing4_1_flash
from sglang_xing4_plugin.xing4_1.config import (
    CANONICAL_ARCHITECTURE,
    FLASH_ARCHITECTURE,
    FLASH_MODEL_TYPE,
    Xing4_1FlashConfig,
)
from sglang_xing4_plugin.xing4_1.flash import (
    MODEL_TYPE,
    PARSER_ALIAS,
    PARSER_NAME,
)

_INDEXER_TYPES = ["full", "full", "shared", "shared", "shared"]


@pytest.fixture(autouse=True)
def _register_plugin():
    xing4_1_flash.register()
    xing4_1_flash.register()  # idempotent


def test_entry_point_discoverable():
    eps = importlib.metadata.entry_points(group="sglang.srt.plugins")
    matches = [ep for ep in eps if ep.name == "xing4_1_flash"]
    assert matches, "entry point sglang.srt.plugins::xing4_1_flash not found"
    assert matches[0].value == "sglang_xing4_plugin.xing4_1.flash:register"


def test_config_registry_includes_xing4_1_flash():
    from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY

    assert MODEL_TYPE in _CONFIG_REGISTRY
    assert _CONFIG_REGISTRY[MODEL_TYPE] is Xing4_1FlashConfig


def test_config_normalizes_flash_architecture():
    config = Xing4_1FlashConfig(
        model_type=MODEL_TYPE,
        architectures=[FLASH_ARCHITECTURE],
        num_hidden_layers=5,
        index_topk=2048,
        indexer_types=_INDEXER_TYPES,
        index_topk_freq=4,
        index_skip_topk_offset=2,
        use_index_cache=True,
    )

    assert config.model_type == FLASH_MODEL_TYPE
    assert config.architectures == [CANONICAL_ARCHITECTURE]
    # Shared-indexer fields survive normalization.
    assert config.indexer_types == _INDEXER_TYPES
    assert config.index_topk_freq == 4
    assert config.index_skip_topk_offset == 2
    assert config.use_index_cache is True


def test_shared_indexer_layers_are_detected():
    from sglang.srt.configs.model_config import dsa_layer_skips_topk

    config = Xing4_1FlashConfig(
        model_type=MODEL_TYPE,
        architectures=[FLASH_ARCHITECTURE],
        num_hidden_layers=5,
        index_topk=2048,
        indexer_types=_INDEXER_TYPES,
        index_topk_freq=4,
        index_skip_topk_offset=2,
    )

    assert [dsa_layer_skips_topk(config, i) for i in range(5)] == [
        False,
        False,
        True,
        True,
        True,
    ]


def test_autoconfig_loads_vendor_config_without_remote_code(tmp_path: Path):
    from transformers import AutoConfig

    config = Xing4_1FlashConfig(
        model_type=MODEL_TYPE,
        architectures=[FLASH_ARCHITECTURE],
        num_hidden_layers=5,
        index_topk=2048,
        indexer_types=_INDEXER_TYPES,
    )
    config.save_pretrained(tmp_path)

    loaded = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)

    assert isinstance(loaded, Xing4_1FlashConfig)
    assert loaded.architectures == [CANONICAL_ARCHITECTURE]


def test_sglang_get_config_normalizes_architecture(tmp_path: Path):
    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.hf_transformers.config import get_config

    Xing4_1FlashConfig(
        model_type=MODEL_TYPE,
        architectures=[FLASH_ARCHITECTURE],
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=5,
        index_topk=2048,
        indexer_types=_INDEXER_TYPES,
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
