# 检索增强问答演示

一个基于 BM25 / TF-IDF 和证据门控的轻量级检索增强问答（RAG）系统。

> 系统在本地知识库中检索相关片段，返回答案、引用和置信度；当证据不足时选择拒答。

## 做了什么

- 24 条本地中文知识片段，覆盖符号推理、神经网络、思维链、ReAct、RAG、BM25、Self-RAG、CRAG、GraphRAG 等内容。
- 使用 TF-IDF 与 BM25 两个检索器，并用倒数排名融合（RRF）合并排序结果。
- 从最相关文档中抽取一句作为答案，并返回引用和证据置信度。
- 当证据置信度低于 0.52 时拒答，减少“没有依据也硬答”的情况。
- 提供 Flask 网页界面，可看到候选文档、相关度、置信度和阈值位置。
- 带一个小型自建评测集和自动评测脚本。

系统采用**抽取式**回答，运行只需要 Python 和 Flask，不需要 GPU。

## 快速运行

要求 Python 3.10 及以上。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

浏览器打开：<http://127.0.0.1:5000>

如果 PowerShell 执行策略不允许激活虚拟环境，也可以直接安装依赖后运行：

```powershell
pip install -r requirements.txt
python app.py
```

运行评测和测试：

```powershell
python scripts/run_eval.py
python -m unittest discover -s tests
```

## 项目结构

```text
ai-course-rag/
├─ app.py                    Flask 网页入口
├─ requirements.txt
├─ rag/
│  ├─ data.py                数据读取、文本切分和二元组分词
│  ├─ retriever.py           TF-IDF、BM25、RRF 混合检索
│  ├─ answerer.py            句子选择与证据置信度
│  └─ pipeline.py            检索—选择—门控—拒答流程
├─ data/
│  ├─ corpus.json            24 条知识片段
│  └─ eval_questions.json    24 条开发/测试问题
├─ scripts/run_eval.py       评测脚本
├─ tests/test_pipeline.py    单元测试
├─ templates/index.html      网页模板
├─ static/style.css          网页样式
└─ docs/
   ├─ architecture.png       系统结构图
   ├─ screenshot.png         完整运行截图
   ├─ screenshot_result.png  结果区截图
   ├─ evaluation.md          实验记录
   └─ evaluation.json        实验明细
```

## 评测结果

测试集包含 14 条可回答问题和 4 条不可回答问题。

| 检索器 | Hit@1 | Hit@3 | MRR |
| --- | ---: | ---: | ---: |
| TF-IDF | 100.0% | 100.0% | 1.000 |
| BM25 | 100.0% | 100.0% | 1.000 |
| BM25 + TF-IDF（RRF） | 100.0% | 100.0% | 1.000 |

| 系统 | 可回答问题准确率 | 引用准确率 | 不可回答问题拒答率 | 总体准确率 |
| --- | ---: | ---: | ---: | ---: |
| 无门控 RAG 基线 | 57.1% | 100.0% | 0.0% | 44.4% |
| 证据门控 RAG | 100.0% | 100.0% | 100.0% | 100.0% |

测试集很小，而且问题表述与知识库较接近，结果只用于验证流程，不能代表真实场景性能。更详细的记录见 [docs/evaluation.md](docs/evaluation.md)。

## 运行演示

1. 打开网页，输入 `大模型幻觉的来源分为哪四类？`，查看回答、置信度和引用。
2. 输入 `RAG 最早由哪位学者系统提出？`，查看另一条带引用回答。
3. 输入 `GraphRAG 支持哪些图数据库？`，查看“证据不足，已拒答”的状态。
4. 停在候选段落区域，可以看到系统保留的检索证据。


## 已知局限

- 只使用词项匹配，不能很好处理同义改写、跨文档归纳和多跳推理。
- 置信度是手工加权得到的启发式分数，不是概率校准结果。
- 测试集只有 24 条，且由本项目自行编写，规模和质量都有限。
- 不包含大模型生成环节，因此不能替代对真实 LLM 幻觉的评测。

## 许可

MIT License。
