# SPDX-License-Identifier: Apache-2.0
"""Shared reasoning format detector for Xing4 family models.

Synced with sglang's in-tree ``Xing4_0Detector`` (which extends
``Qwen3Detector``). All Xing4 versions share the same ``<think>`` / ``</think>``
markers and the template's ``enable_thinking`` switch.
"""

from __future__ import annotations

from sglang.srt.parser.reasoning_parser import Qwen3Detector


class Xing4ReasoningDetector(Qwen3Detector):
    """Detector for Xing4 family models.

    Xing4 models reuse Qwen3's reasoning markers, injected into the prompt via
    the template's ``enable_thinking`` parameter.

    When ``enable_thinking=True``:
      The model generates reasoning content followed by the close marker and
      then the answer.

    When ``enable_thinking=False``:
      The model generates the answer directly without any markers.

    ``force_nonempty_content=True`` acts as a safety net: if the model omits
    the close tag, the accumulated reasoning is reclassified as normal text
    so the answer is never lost in the text field.
    """

    def __init__(
        self,
        stream_reasoning: bool = True,
        force_reasoning: bool = False,
        continue_final_message: bool = False,
        previous_content: str = "",
        force_nonempty_content: bool = True,
    ):
        super().__init__(
            stream_reasoning=stream_reasoning,
            force_reasoning=force_reasoning,
            continue_final_message=continue_final_message,
            previous_content=previous_content,
            force_nonempty_content=force_nonempty_content,
        )
