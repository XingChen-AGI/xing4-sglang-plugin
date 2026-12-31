# SGLang Xing4 Plugin

[English](README.md) | [简体中文](README_ZH.md)

> This document targets Linux systems and Bash-compatible shells.

This package provides XingChen Xing4 family support for
[SGLang](https://github.com/sgl-project/sglang) as an out-of-tree plugin. It
enables loading and serving Xing4 checkpoints **without modifying the SGLang
source tree**. Each model version registers through its own
`sglang.srt.plugins` entry point:

| Entry point | Checkpoints | Model implementation | Parser names |
|---|---|---|---|
| `xing4_0` | `Xing4_0ForCausalLM` (`model_type: "xing4_0"`) | vendored `Xing4_0ForCausalLM` (in-tree on current SGLang; plugin stands down) | `xing4_0` |
| `xing4_1_preview` | `Xing4.1-Preview` (`model_type: "Xing4.1-Preview"`) | reuses SGLang's in-tree MLA + DSA model implementation | `xing4_1_preview`, `xing4_0` |
| `xing4_1_flash` | Xing4.1-Flash (`model_type: "xing4_1_flash"`, `Xing4_1FlashForCausalLM`) | reuses SGLang's in-tree MLA + DSA model implementation (config normalized to the in-tree architecture, including shared-indexer support) | `xing4_1_flash`, `xing4_0` |

All versions share the Xing-family reasoning parser (think-block extraction)
and tool-call parser (JSON, name+JSON and tag-based calls) in
`sglang_xing4_plugin.parsers`. `xing4_0` is the stable family parser name and
works for every version; version-specific names are also registered.

The Xing4_0 implementation originates from SGLang PR
[#39793](https://github.com/sgl-project/sglang/pull/39793) and is synced with
the current SGLang `main` tree. It does not ship custom CUDA kernels; it reuses
SGLang's existing MLA / MoE / mHC / DeepGEMM / FlashInfer runtime.

## Xing4_0 model capabilities

Xing4_0 features MLA (Multi-head Latent Attention), a MoE (Mixture-of-Experts)
block, an optional DSA indexer, and replaces the standard residual connection
with Manifold-constrained Hyper-Connections (mHC): the residual stream is
expanded into `hc_mult` parallel streams that are mixed by input-dependent,
doubly-stochastic matrices produced by a Sinkhorn-Knopp projection.

Notes:

- mHC mode (`hc_mult > 1`) requires `bfloat16` and does not support pipeline
  parallelism yet; the plugin raises a clear error otherwise.
- Both DSA (`index_topk`/`index_n_heads` present) and non-DSA variants are
  supported.
- Older configs describing RoPE through `rope_scaling` are converted
  automatically.

## Install

Install SGLang first, then install this package into the **same Python
environment**. The editable install is important because SGLang discovers the
plugin through the `sglang.srt.plugins` entry-point metadata.

```bash
pip install -e . --no-deps
```

`--no-deps` prevents the plugin from replacing the SGLang installation already
selected for the environment. Verify that the entry points are visible to the
interpreter used to launch SGLang:

```bash
python -c "from importlib.metadata import entry_points; \
print([(e.name, e.value) for e in entry_points(group='sglang.srt.plugins')])"
```

The output should include:

```
('xing4_0', 'sglang_xing4_plugin.xing4_0:register')
('xing4_1_preview', 'sglang_xing4_plugin.xing4_1.preview:register')
('xing4_1_flash', 'sglang_xing4_plugin.xing4_1.flash:register')
```

Adding `src/` to `PYTHONPATH` alone is **not** sufficient for normal plugin
discovery because entry points come from installed package metadata.

## Usage

Complete example (using Xing4.1-Flash; for Xing4_0 or Xing4.1-Preview, only
change `MODEL_PATH` and `--served-model-name`):

```bash
MODEL_PATH=/path/to/xing4.1-flash

export FLASHINFER_DISABLE_VERSION_CHECK=1

sglang serve "${MODEL_PATH}" \
  --served-model-name xing4_1_flash \
  --trust-remote-code \
  --tp-size 8 \
  --context-length 262144 \
  --reasoning-parser xing4_0 \
  --tool-call-parser xing4_0 \
  --host 0.0.0.0 \
  --port 30000
```

Notes:

- `xing4_0` is the stable family parser name accepted by all three entry
  points; `xing4_1_preview` / `xing4_1_flash` are also valid.
- Add `--chat-template /path/to/chat_template.jinja` to override the
  checkpoint's template.
- Thinking is controlled by the chat template's `enable_thinking` parameter;
  Xing4 templates default to enabled. Clients can pass
  `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` to disable
  it.
- Adjust `--tp-size`, `--context-length`, and other serving knobs for your
  hardware.

EAGLE speculative decoding (fully automatic — set only `speculative-algorithm`):

```bash
sglang serve /path/to/xing4-model \
  --trust-remote-code \
  --speculative-algorithm EAGLE
```

> **Gotcha:** SGLang 0.5.x requires either fully automatic (no
> `num_steps`/`topk`/`draft_tokens`), fully manual (all three), or adaptive
> (`--speculative-adaptive`). Setting only two of the three triggers an
> `AssertionError`.

If SGLang already provides `Xing4_0ForCausalLM` in tree, the `xing4_0` entry
point logs a stand-down message and leaves the in-tree implementation active.
To explicitly use the vendored implementation:

```bash
XING4_0_PLUGIN_OVERRIDE=1 sglang serve /path/to/xing4_0-model ...
```

## Reasoning format

The chat template injects the think-start marker into the prompt via
`add_generation_prompt`; the model itself does not emit it again. Generated
output therefore looks like:

- thinking enabled: `<think>reasoning ... </think> content`
- thinking disabled (via `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`): pure content, no markers.

## Tool-call format

Tool calls are emitted inside the model's tool-call sentinel tags
(`<tool_call>` ... `</tool_call>`, exposed as `TOOL_START_TOKEN` /
`TOOL_END_TOKEN` in `sglang_xing4_plugin.parsers.tool_call`). Three payload
forms are recognized:

1. JSON: `{"name": "func", "arguments": {...}}`
2. name + JSON arguments: `func{"arguments": {...}}`
3. tag-based:

```
func
<param_key>arg1</param_key>
<param_value>value1</param_value>
...
```

Values declared as integer / number / boolean / JSON in the tool schema are
converted to their JSON types; string-typed values are kept verbatim.
Unknown tool calls are skipped by default; set
`SGLANG_FORWARD_UNKNOWN_TOOLS=1` to forward them instead.

## Plugin loading and allowlists

General plugins are loaded automatically by SGLang unless `SGLANG_PLUGINS` is
set as an allowlist. Use the entry-point name for the checkpoint family you
serve (`xing4_0`, `xing4_1_preview` or `xing4_1_flash`):

```bash
SGLANG_PLUGINS=xing4_1_flash sglang serve /path/to/xing4.1-flash ...
```

## Compatibility and maintenance

The vendored Xing4_0 model imports SGLang's internal runtime-layer APIs. The
`TESTED_SGLANG` value in each version module records the tested revision. When
upgrading SGLang, re-run the tests and check for drift.

Beyond the model class, upstream PR#39793 touched several SGLang internals
(frozenset architecture lists, `ModelConfig` draft remapping, the `mhc_pre`
split-k kernel, and the EAGLE draft path auto-default). These remain as lazy,
idempotent `HookRegistry` hooks under `sglang_xing4_plugin.xing4_0.compat`.
Every item is safe to install on an already-patched build and can be killed
individually with `XING4_0_COMPAT_OFF=1` (whole layer) or
`XING4_0_COMPAT_<ITEM>=0` (single item). Once everything is in-tree,
`register()` stands down automatically.

Xing4.1-Preview and Xing4.1-Flash only need native config registration and
parser aliases; their architectures are normalized to the in-tree MLA + DSA
architecture so no core SGLang patch is required.

The plugin logs both the tested revision and the running SGLang version when
it registers, making version drift visible in the server log.

## Tests

The plugin tests do not require a GPU or model weights. After installing the
plugin in the test environment, run:

```bash
python -m pytest tests/xing4_0 tests/xing4_1 -q
```

The tests cover entry-point discovery, config registration and normalization,
shared-indexer layer detection, parser registration/extraction, and the
transitional compat hooks. `tests/golden/` contains scripts for manual A/B
output comparison against a running server.

## Project layout

```
xing4-sglang-plugin/
+-- src/sglang_xing4_plugin/
|   +-- __init__.py                  # package metadata only
|   +-- common/
|   |   +-- registry.py              # config / model / parser registration helpers
|   +-- parsers/
|   |   +-- reasoning.py             # shared Xing4 reasoning detector
|   |   +-- tool_call.py             # shared Xing4 tool-call detector
|   +-- xing4_0/
|   |   +-- __init__.py              # xing4_0 register() entry point
|   |   +-- config.py                # Xing4_0Config
|   |   +-- model.py                 # vendored Xing4_0 model
|   |   +-- compat/                  # transitional HookRegistry hooks
|   +-- xing4_1/
|       +-- config.py                # Xing4.1 Preview / Flash configs
|       +-- preview.py               # Xing4.1-Preview entry point
|       +-- flash.py                 # Xing4.1-Flash entry point
+-- tests/
|   +-- conftest.py
|   +-- xing4_0/
|   |   +-- test_smoke.py
|   |   +-- test_compat.py
|   +-- xing4_1/
|   |   +-- test_preview.py
|   |   +-- test_flash.py
|   +-- golden/
+-- pyproject.toml
```

## License

Apache-2.0. The vendored SGLang implementation retains its upstream copyright
headers.

### Citation
If you find our work useful, please cite:

```
@misc{lab2026telechatxing4advancingfrontier,
      title={TeleChat to Xing4: Advancing Frontier Agentic Models on Domestic Chips and Frameworks}, 
      author={Xingchen AGI Lab and Baotian Hu and Bingkai Yang and Boyang Wang and Changzai Pan and Chao Lyu and Chao Wang and Chen Li and Chenshuo Pan and Chenyu Lin and Chenyuan Zhang and Chongming Liu and Dawei Fan and Di Wu and Dong Guo and Dong Li and Dongfang Li and Enlin Liu and Fanye Xiao and Fengkai Li and Fubei Yao and Gang Lin and Han Gao and Hanming Wu and Haowei He and Huapeng Liu and Hua Wang and Huinan Xu and Jiahong Xiong and Jiaxin Peng and Jianxiang Ma and Jianxing Zhuge and Jie Zhang and Ji Xiong and Jinglin Chen and Jingqi Li and Jingxuan Li and Jiwang Ye and Junchen Li and Junbiao Li and Junyang Wu and Kaidong Yu and Kaipeng Jia and Kehai Chen and Kuai Li and Laobin Liu and Lei Li and Libo Qin and Lingling Shi and Luwen Pu and Menghao Xu and Mengjiao Bao and Mengqi Chen and Min Zhang and Mingrui Wang and Naying Wang and Peicong Han and Peiming Guo and Pengfei Li and Qiang Feng and Qi Wang and Qingjun Zhu and Qingli Li and Qitai Ding and Qiyi Xie and Quanchao Zhao and Rongbao Han and Rui Xue and Ruiyu Fang and Ruiting Song and Shijie Li and Shiquan Wang and Shuangyong Song and Sishi Xiong and Teng Su and Wankang Bao and Weijie Zhang and Wei Mao and Weiwei Fu and Weiyang Huang and Wenmin Deng and Wenqing Hu and Wujie Zhong and Xi Yu and Xiaohui Hu and Xiaomin Fang and Xiaomeng Huang and Xiaoqiong Shi and Xiaotong Shang and Xiaoyu Li and Xinglei Xu and Xin Jiang and Xin Wang and Xin Zhang and Xinzhang Liu and Xue Liu and Xuefeng Bai and Xuewei He and Yahan Li and Yanhan Zhang and Yanlei Xue and Yanzhang Wu and Yang Yu and Yi Liu and Yin Zhang and Yingyan Li and Yitong Yao and Yixuan Li and Yongqiang Xia and Yongxiang Li and Yinzhou Zhu and Yu Zhao and Yuhao Jiang and Yunpeng Zhang and Yuting Lin and Yuxuan Wu and Yuyao Huang and Yuyi Wang and Zebo Peng and Zhenwu Pei and Zhenxiong Li and Zhao Wang and Zhaoxi Zhang and Zhihao Yang and Zhiqiang Dong and Zhiwei Yan and Zhilong Lu and Zhonghao Guo and Zhongheng Wu and Zhongjiang He and Zhongqiu Li and Zhu Yuan and Zhuoru Jiang and Zhuoyi Wei and Zijia Guo and Zilu Huang and Zhipeng Guo and Zirui Li and Zihan Wang},
      year={2026},
      eprint={2611.22115},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2611.22115}, 
}

@misc{liu2025trainingreporttelechat3moe,
      title={Training Report of TeleChat3-MoE}, 
      author={Xinzhang Liu and Chao Wang and Zhihao Yang and Zhuo Jiang and Xuncheng Zhao and Haoran Wang and Lei Li and Dongdong He and Luobin Liu and Kaizhe Yuan and Han Gao and Zihan Wang and Yitong Yao and Sishi Xiong and Wenmin Deng and Haowei He and Kaidong Yu and Yu Zhao and Ruiyu Fang and Yuhao Jiang and Yingyan Li and Xiaohui Hu and Xi Yu and Jingqi Li and Yanwei Liu and Qingli Li and Xinyu Shi and Junhao Niu and Chengnuo Huang and Yao Xiao and Ruiwen Wang and Fengkai Li and Luwen Pu and Kaipeng Jia and Fubei Yao and Yuyao Huang and Xuewei He and Zhuoru Jiang and Ruiting Song and Rui Xue and Qiyi Xie and Jie Zhang and Zilu Huang and Zhaoxi Zhang and Zhilong Lu and Yanhan Zhang and Yin Zhang and Yanlei Xue and Zhu Yuan and Teng Su and Xin Jiang and Shuangyong Song and Yongxiang Li and Xuelong Li},
      year={2025},
      eprint={2512.24157},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2512.24157}, 
}

@misc{wang2025technicalreporttelechat2telechat25,
      title={Technical Report of TeleChat2, TeleChat2.5 and T1}, 
      author={Zihan Wang and Xinzhang Liu and Yitong Yao and Chao Wang and Yu Zhao and Zhihao Yang and Wenmin Deng and Kaipeng Jia and Jiaxin Peng and Yuyao Huang and Sishi Xiong and Zhuo Jiang and Kaidong Yu and Xiaohui Hu and Fubei Yao and Ruiyu Fang and Zhuoru Jiang and Ruiting Song and Qiyi Xie and Rui Xue and Xuewei He and Yanlei Xue and Zhu Yuan and Zhaoxi Zhang and Zilu Huang and Shiquan Wang and Xin Wang and Hanming Wu and Mingyuan Wang and Xufeng Zhan and Yuhan Sun and Zhaohu Xing and Yuhao Jiang and Bingkai Yang and Shuangyong Song and Yongxiang Li and Zhongjiang He and Xuelong Li},
      year={2025},
      eprint={2507.18013},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2507.18013}, 
}
```
