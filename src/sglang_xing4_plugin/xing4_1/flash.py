# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree Xing4.1-Flash compatibility for SGLang.

Xing4.1-Flash checkpoints are V3.2 DSA models that share one indexer across
every four layers (``indexer_types``). They ship a custom ``model_type``
(``"xing4_1_flash"``) and architecture name (``"Xing4_1FlashForCausalLM"``)
whose ``auto_map`` points at files that do not exist in the checkpoint.

This entry point registers a native config class that normalizes the
architecture to the in-tree V3.2 architecture and registers the Xing-family
parser aliases. The in-tree model implementation already handles DSA,
shared indexers and MTP drafts, so no model code is needed.

The module imports only the standard library at import time. SGLang loads
plugins in multiple processes (CLI, launch server, engine, scheduler), so
registration must stay cheap, lazy, and safe to call more than once.
"""

from __future__ import annotations

import logging

from sglang_xing4_plugin.common import registry

__all__ = [
    "MODEL_TYPE",
    "PARSER_ALIAS",
    "PARSER_NAME",
    "TESTED_SGLANG",
    "register",
]

logger = logging.getLogger(__name__)

MODEL_TYPE = "xing4_1_flash"
TESTED_SGLANG = "1ca3ef10e8 (main)"

# ``xing4_0`` is the stable family parser name; ``xing4_1_flash`` is the
# version-specific alias.
PARSER_NAME = "xing4_1_flash"
PARSER_ALIAS = "xing4_0"
_PARSER_NAMES = (PARSER_NAME, PARSER_ALIAS)


def _register_config() -> None:
    from sglang_xing4_plugin.xing4_1.config import Xing4_1FlashConfig

    registry.register_config(MODEL_TYPE, Xing4_1FlashConfig)


def _register_parsers() -> None:
    from sglang_xing4_plugin.parsers.reasoning import Xing4ReasoningDetector
    from sglang_xing4_plugin.parsers.tool_call import Xing4ToolCallDetector

    registry.register_parser_names(
        _PARSER_NAMES,
        Xing4ReasoningDetector,
        Xing4ToolCallDetector,
    )


def register() -> None:
    """Register Xing4.1-Flash with SGLang's ``sglang.srt.plugins`` entry point."""
    import sglang

    _register_config()
    _register_parsers()
    logger.info(
        "sglang-xing4-plugin[xing4_1_flash]: registered support for model_type "
        "%s (tested against SGLang %s, running %s, parsers: %s)",
        MODEL_TYPE,
        TESTED_SGLANG,
        sglang.__version__,
        f"{PARSER_NAME}/{PARSER_ALIAS}",
    )
