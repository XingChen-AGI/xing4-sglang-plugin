# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree XingChen Xing4_0 support for SGLang.

Entry point group: ``sglang.srt.plugins``. SGLang loads plugins at four
process points (cli/serve, launch_server, engine subprocess launcher, and
the scheduler process), so registration must be cheap, lazy, and safe to
call more than once.

The vendored code originates from sglang PR
https://github.com/sgl-project/sglang/pull/39793 (branch ``support_xing4_0``).
Once that PR merges, this plugin stands down automatically.

Note: the in-tree patch also touches ModelConfig internals, arg group arch
lists, and the mhc_pre splitk kernel; those pieces are carried by
``sglang_xing4_plugin.xing4_0.compat`` hooks until the upstream PR merges.
The compat layer installs itself at the end of :func:`register` (i.e. only
when not standing down) and is idempotent on top of in-tree builds.
"""

from __future__ import annotations

import logging
import os

from sglang_xing4_plugin.common import registry

__all__ = [
    "ARCHITECTURE",
    "MODELS_PACKAGE",
    "OVERRIDE_ENV",
    "PARSER_NAME",
    "TESTED_SGLANG",
    "register",
]

logger = logging.getLogger(__name__)

ARCHITECTURE = "Xing4_0ForCausalLM"
PARSER_NAME = "xing4_0"
MODELS_PACKAGE = __name__
# support_xing4_0 branch tip == upstream PR sglang-project/sglang#39793 head;
# the model layer is ported to the 0.5.x stage-boundary API (append_stages).
TESTED_SGLANG = "1ca3ef10e8 (main)"
OVERRIDE_ENV = "XING4_0_PLUGIN_OVERRIDE"

_TRUE = frozenset({"1", "true", "yes", "on"})


def _override_requested() -> bool:
    """Return whether the operator explicitly requested an override."""
    return os.environ.get(OVERRIDE_ENV, "").strip().lower() in _TRUE


def _register_model(overwrite: bool) -> None:
    """Register the vendored model package with SGLang's ModelRegistry."""
    registry.register_model_package(MODELS_PACKAGE, overwrite=overwrite)


def _register_config() -> None:
    """Expose Xing4_0Config through SGLang's and AutoConfig's registries."""
    from sglang_xing4_plugin.xing4_0.config import Xing4_0Config

    registry.register_config(Xing4_0Config.model_type, Xing4_0Config)


def _register_parsers() -> None:
    """Register the Xing4_0 reasoning and tool-call parsers."""
    from sglang_xing4_plugin.parsers.reasoning import Xing4ReasoningDetector
    from sglang_xing4_plugin.parsers.tool_call import Xing4ToolCallDetector

    registry.register_parser_names(
        (PARSER_NAME,),
        Xing4ReasoningDetector,
        Xing4ToolCallDetector,
        overwrite=True,
    )


def _install_compat() -> None:
    """Install the transitional compat hooks.

    Only reached when not standing down. Every item is idempotent, so
    installing over an in-tree-aware build (OVERRIDE mode) is safe.
    """
    from sglang_xing4_plugin.xing4_0 import compat

    compat.install_all()


def register() -> None:
    """Register Xing4_0 with SGLang's ``sglang.srt.plugins`` entry point."""
    from sglang.srt.models.registry import ModelRegistry

    in_tree = ARCHITECTURE in ModelRegistry.get_supported_archs()
    if in_tree and not _override_requested():
        logger.info(
            "sglang-xing4-plugin[xing4_0]: %s is already supported in tree; "
            "standing down. Set %s=1 to override with the vendored copy.",
            ARCHITECTURE,
            OVERRIDE_ENV,
        )
        return

    # in_tree + override: register with overwrite so we replace the in-tree
    # class instead of raising "already registered".
    _register_model(overwrite=in_tree)
    _register_config()
    _register_parsers()
    _install_compat()
    logger.info(
        "sglang-xing4-plugin[xing4_0]: registered %s (models=%s, parser=%s, "
        "vendored from sglang commit %s)",
        ARCHITECTURE,
        MODELS_PACKAGE,
        PARSER_NAME,
        TESTED_SGLANG,
    )
