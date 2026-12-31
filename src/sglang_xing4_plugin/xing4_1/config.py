# SPDX-License-Identifier: Apache-2.0
"""Transformers configurations for Xing4.1 Preview / Flash checkpoints.

Xing4.1 checkpoints are V3.2 DSA models under vendor-specific naming:

- Xing4.1-Preview uses ``model_type: "Xing4.1-Preview"`` with the in-tree
  ``DeepseekV32ForCausalLM`` architecture already;
- Xing4.1-Flash uses ``model_type: "xing4_1_flash"`` and
  ``architectures: ["Xing4_1FlashForCausalLM"]``, and its ``auto_map`` points
  at config/modeling files that are not shipped in the checkpoint.

Both classes subclass the V3 config schema and normalize the Flash
architecture to the in-tree V3.2 architecture, so SGLang's DSA, MLA, shared
indexer and MTP draft paths apply unchanged. The vendor ``model_type`` is
kept on purpose: SGLang's ``HfModelConfigParser`` reloads configs through
``_CONFIG_REGISTRY[config.model_type]``, so keeping the vendor key guarantees
the reload goes through this class and keeps the architecture normalization.
"""

from __future__ import annotations

from transformers import DeepseekV3Config

PREVIEW_MODEL_TYPE = "Xing4.1-Preview"
FLASH_MODEL_TYPE = "xing4_1_flash"
FLASH_ARCHITECTURE = "Xing4_1FlashForCausalLM"
CANONICAL_ARCHITECTURE = "DeepseekV32ForCausalLM"


def _normalize_architecture(config: DeepseekV3Config) -> None:
    if config.architectures == [FLASH_ARCHITECTURE]:
        config.architectures = [CANONICAL_ARCHITECTURE]


class Xing4_1PreviewConfig(DeepseekV3Config):
    model_type = PREVIEW_MODEL_TYPE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _normalize_architecture(self)


class Xing4_1FlashConfig(DeepseekV3Config):
    model_type = FLASH_MODEL_TYPE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _normalize_architecture(self)
