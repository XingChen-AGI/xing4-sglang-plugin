# SGLang Xing4 插件

[English](README.md) | [简体中文](README_ZH.md)

> 本文档面向 Linux 系统及 Bash 兼容终端。

本软件包以 out-of-tree 插件的形式为 [SGLang](https://github.com/sgl-project/sglang) 提供 XingChen Xing4 系列模型支持，无需修改 SGLang 源码即可加载并服务 Xing4 系列权重。每个模型版本通过各自的 `sglang.srt.plugins` entry point 注册：

| Entry point | 对应权重 | 模型实现 | Parser 名称 |
|---|---|---|---|
| `xing4_0` | `Xing4_0ForCausalLM`（`model_type: "xing4_0"`） | 插件内 vendored 的 `Xing4_0ForCausalLM`（当前 SGLang 已内置，插件自动 stand-down） | `xing4_0` |
| `xing4_1_preview` | `Xing4.1-Preview`（`model_type: "Xing4.1-Preview"`） | 复用 SGLang 内置的 MLA + DSA 模型实现 | `xing4_1_preview`、`xing4_0` |
| `xing4_1_flash` | Xing4.1-Flash（`model_type: "xing4_1_flash"`、`Xing4_1FlashForCausalLM`） | 复用 SGLang 内置的 MLA + DSA 模型实现（配置归一化为内置架构，包含共享 indexer 支持） | `xing4_1_flash`、`xing4_0` |

所有版本共享 `sglang_xing4_plugin.parsers` 中的 Xing 系列 reasoning parser（think 块提取）和 tool-call parser（JSON、name+JSON 及 tag 格式）。`xing4_0` 是稳定的系列 parser 名称，适用于所有版本；同时也会注册各版本专属名称。

Xing4_0 实现来自 SGLang PR
[#39793](https://github.com/sgl-project/sglang/pull/39793)，并已与当前 SGLang `main` 同步。插件不包含自定义 CUDA kernel，复用 SGLang 现有的 MLA / MoE / mHC / DeepGEMM / FlashInfer 运行时。

## Xing4_0 模型特性

Xing4_0 采用 MLA（Multi-head Latent Attention）、MoE（Mixture-of-Experts）块、可选的 DSA indexer，并用 Manifold-constrained Hyper-Connections（mHC）替代标准残差连接：残差流被扩展为 `hc_mult` 条并行流，由 Sinkhorn-Knopp 投影生成的、依赖输入的 doubly-stochastic 矩阵进行混合。

说明：

- mHC 模式（`hc_mult > 1`）要求 `bfloat16`，暂不支持 pipeline parallelism；否则插件会给出明确报错。
- 同时支持 DSA（存在 `index_topk`/`index_n_heads`）和非 DSA 变体。
- 使用旧字段 `rope_scaling` 描述 RoPE 的配置会自动转换。

## 安装

请先安装 SGLang，再将本包装到**同一个 Python 环境**中。建议使用 editable 安装，因为 SGLang 通过 `sglang.srt.plugins` entry-point 元数据发现插件。

```bash
pip install -e . --no-deps
```

`--no-deps` 可避免插件替换环境中已经选好的 SGLang 版本。安装后确认 entry point 对启动 SGLang 的解释器可见：

```bash
python -c "from importlib.metadata import entry_points; \
print([(e.name, e.value) for e in entry_points(group='sglang.srt.plugins')])"
```

输出中应包含：

```
('xing4_0', 'sglang_xing4_plugin.xing4_0:register')
('xing4_1_preview', 'sglang_xing4_plugin.xing4_1.preview:register')
('xing4_1_flash', 'sglang_xing4_plugin.xing4_1.flash:register')
```

仅将 `src/` 加入 `PYTHONPATH` **不足以**让 SGLang 正常发现插件，因为 entry point 来自已安装包的元数据。

## 使用

完整启动命令示例（以 Xing4.1-Flash 为例；启动 Xing4_0 或 Xing4.1-Preview 时只需替换 `MODEL_PATH` 和 `--served-model-name`）：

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

说明：

- `xing4_0` 是稳定的 Xing4 系列 parser 名称，三个 entry point 都注册了它；也可以使用 `xing4_1_preview` 或 `xing4_1_flash`。
- 如需覆盖权重目录自带的 chat template，可加 `--chat-template /path/to/chat_template.jinja`。
- thinking 由 chat template 的 `enable_thinking` 参数控制，Xing4 模板默认开启；客户端可通过 `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` 关闭。
- `--tp-size`、`--context-length` 及其他服务参数请按实际硬件调整。

EAGLE 投机解码（完全自动模式——只设置 `speculative-algorithm`）：

```bash
sglang serve /path/to/xing4-model \
  --trust-remote-code \
  --speculative-algorithm EAGLE
```

> **注意：** SGLang 0.5.x 要求要么完全自动（不设置 `num_steps`/`topk`/`draft_tokens`），要么完全手动（三个都设置），要么使用 adaptive（`--speculative-adaptive`）。只设置其中两个会触发 `AssertionError`。

如果 SGLang 已内置提供 `Xing4_0ForCausalLM`，`xing4_0` entry point 会打印 stand-down 日志并保留内置实现。若需强制使用插件中的 vendored 实现，可设置：

```bash
XING4_0_PLUGIN_OVERRIDE=1 sglang serve /path/to/xing4_0-model ...
```

## Reasoning 格式

chat template 会通过 `add_generation_prompt` 将 think 起始标记写入 prompt，模型本身不会再次输出该标记。因此生成结果形如：

- 开启 thinking：`<think>reasoning ... </think> content`
- 关闭 thinking（通过 `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`）：纯 content，无任何标记

## Tool-call 格式

工具调用包含在模型的工具调用哨兵标签中（`<tool_call>` ... `</tool_call>`，对应 `sglang_xing4_plugin.parsers.tool_call` 中的 `TOOL_START_TOKEN` / `TOOL_END_TOKEN`）。支持三种 payload 形式：

1. JSON：`{"name": "func", "arguments": {...}}`
2. name + JSON 参数：`func{"arguments": {...}}`
3. tag 格式：

```
func
<param_key>arg1</param_key>
<param_value>value1</param_value>
...
```

在 tool schema 中声明为 integer / number / boolean / JSON 的参数值会转换成对应的 JSON 类型；声明为 string 的参数值保持原样。默认会跳过未知工具调用；设置 `SGLANG_FORWARD_UNKNOWN_TOOLS=1` 后会将其转发给客户端。

## 插件加载与白名单

除非设置了 `SGLANG_PLUGINS` 白名单，否则 SGLang 会自动加载 general plugins。使用白名单时，请填写所服务权重对应的 entry-point 名称（`xing4_0`、`xing4_1_preview` 或 `xing4_1_flash`）：

```bash
SGLANG_PLUGINS=xing4_1_flash sglang serve /path/to/xing4.1-flash ...
```

## 兼容性与维护

vendored 的 Xing4_0 模型依赖 SGLang 内部运行时层 API。每个版本模块中的 `TESTED_SGLANG` 记录了测试时对应的 SGLang 版本。升级 SGLang 时请重新运行测试并检查 API 漂移。

除模型类外，上游 PR#39793 还改动了若干 SGLang 内部逻辑（架构 frozenset 列表、`ModelConfig` draft 重映射、`mhc_pre` split-k kernel、EAGLE draft 路径自动默认值）。这些逻辑以惰性、幂等的 `HookRegistry` 钩子形式保留在 `sglang_xing4_plugin.xing4_0.compat` 中。每项钩子在已打补丁的构建上重复安装都是安全的，并可用 `XING4_0_COMPAT_OFF=1`（整层关闭）或 `XING4_0_COMPAT_<ITEM>=0`（单项关闭）关闭。当这些能力全部进入 SGLang 主仓后，`register()` 会自动 stand-down。

Xing4.1-Preview 和 Xing4.1-Flash 只需要注册原生 config 类和 parser 别名；其架构会归一化为内置的 MLA + DSA 架构，因此不需要修改 SGLang 核心代码。

插件在注册时会同时打印测试过的版本和当前运行的 SGLang 版本，便于在服务日志中发现版本漂移。

## 测试

插件测试不需要 GPU 或模型权重。在测试环境中安装插件后执行：

```bash
python -m pytest tests/xing4_0 tests/xing4_1 -q
```

测试覆盖 entry point 发现、config 注册与归一化、共享 indexer 层识别、parser 注册/提取，以及过渡期 compat 钩子。`tests/golden/` 中提供用于和运行中服务做人工 A/B 对比输出的脚本。

## 项目结构

```
xing4-sglang-plugin/
+-- src/sglang_xing4_plugin/
|   +-- __init__.py                  # 仅包元数据
|   +-- common/
|   |   +-- registry.py              # config / model / parser 注册辅助
|   +-- parsers/
|   |   +-- reasoning.py             # 共享 Xing4 reasoning detector
|   |   +-- tool_call.py             # 共享 Xing4 tool-call detector
|   +-- xing4_0/
|   |   +-- __init__.py              # xing4_0 register() 入口
|   |   +-- config.py                # Xing4_0Config
|   |   +-- model.py                 # vendored Xing4_0 模型
|   |   +-- compat/                  # 过渡期 HookRegistry 钩子
|   +-- xing4_1/
|       +-- config.py                # Xing4.1 Preview / Flash 配置
|       +-- preview.py               # Xing4.1-Preview 入口
|       +-- flash.py                 # Xing4.1-Flash 入口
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

Apache-2.0。vendored 的 SGLang 实现保留其上游版权声明。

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
