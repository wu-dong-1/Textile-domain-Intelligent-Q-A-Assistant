# 纺织领域问答原型

第一阶段原型支持导入 UTF-8 文本、切分知识片段、关键词检索、可选向量混合检索，以及带来源的回答。未配置模型接口时使用离线摘录模式，方便先检查资料和检索效果。

## 启动

需要 Python 3.10 或更新版本。

```powershell
cd textile_qa
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m textile_qa.cli ingest .\textile_qa\sample_data
python -m textile_qa.cli serve
```

打开 <http://127.0.0.1:8000>，先添加纺织资料，再提问。也可以从命令行导入 `.txt` 文件：

```powershell
python -m textile_qa.cli ingest .\textile_qa\sample_data
python -m textile_qa.cli ask "棉纤维的公定回潮率是多少？"
```

## DeepSeek 配置

复制 `.env.example` 为 `.env`，填写 DeepSeek API Key。默认地址为 `https://api.deepseek.com`，聊天模型为 `deepseek-chat`。DeepSeek 聊天模型不提供此处使用的嵌入接口，因此默认用本地词项检索，再由 DeepSeek 根据检索到的片段生成回答并标注来源。若要启用向量检索，请另行配置兼容的嵌入服务和 `EMBEDDING_MODEL`。

启用嵌入模型后，请重新导入资料以生成向量。重复导入同一来源会更新该来源的知识片段。

进程环境变量会覆盖 `.env` 中同名配置。`.env` 已列入 `.gitignore`，请勿提交密钥。

## HTTP 接口

- `POST /api/documents` 接收 `title`、`source`、`text`
- `POST /api/chat` 接收 `question`
- `GET /health` 返回运行状态

## 会话、资料与数据管理

会话支持搜索、改名、置顶、删除和清空。会话及资料目录保存在本机 SQLite 数据库中，自动清理默认关闭，置顶会话会跳过清理。可以在侧栏下载完整 JSON 备份、确认后恢复备份，或将当前会话导出为 Markdown。恢复会覆盖当前资料和聊天记录，请先下载现有备份。

资料导入支持 TXT、Markdown、CSV、可提取文本的 PDF、DOCX 和 XLSX/XLSM。选择文件后会先在页面展示解析结果，确认正文无误后才写入知识库。扫描版 PDF 通常需要 OCR，本原型不执行 OCR。资料可在目录中编辑或删除。回答提供复制和有帮助/没帮助反馈按钮。

数据库默认在 `data/knowledge.sqlite3`。请定期下载备份。资料和对话不会上传到远端，发给 DeepSeek 的请求会包含当前问题、该会话历史和检索到的专业资料片段。

SQLite 数据库默认保存在 `data/knowledge.sqlite3`，可通过 `TEXTILE_QA_DATABASE` 更改。模型密钥从本地 `.env` 或进程环境变量读取。

## RAG 检索与回答评测

项目附有 10 道纺织专业问题的小规模评测集，包含目标资料、答案要点和禁止无依据断言项。重跑词项检索评测和端到端评测：

```powershell
python evaluate_rag.py --retrieval-only --output data/evaluation/baseline_retrieval_v2.json
python evaluate_rag.py --output data/evaluation/end_to_end_v3.json
```

运行端到端评测需要本地 `.env` 中配置 DeepSeek API。输出会记录知识库内容哈希、检索片段、回答上下文、引用编号和模型模式，便于复核。

最近一次端到端运行使用 DeepSeek `deepseek-chat`、空会话历史、10 份资料和 84 个片段，完整结果在 `data/evaluation/end_to_end_v3.json`。文档 Hit@3 为 1.00，Recall@3 为 0.95，MRR 为 0.95。真实回答上下文含目标资料的比例为 1.00，回答中编号引用指向目标资料的比例为 1.00，10 题均使用模型生成，没有降级为摘录。这些自动指标只说明资料检索和编号对应情况，不能说明陈述都正确或引用确实支持对应陈述。小规模评测也不代表对所有提问的泛化效果。相同语料的独立词项检索结果保存在 `data/evaluation/baseline_retrieval_v2.json`。

本轮逐题复核和评分保存在 `data/evaluation/review_v3.md` 及 v3 端到端 JSON 的 `manual_score` 字段。初轮结果保留在 `data/evaluation/review_v1.md`，中间运行保留在 `end_to_end_v2.json`。评分基于现有资料与题目要点，属于本项目的模型辅助复核，尚未经过独立领域专家盲审。标准适用性和时效性仍需查询官方现行文本。

针对 TQ005 和 TQ008 的来源核查记录在 `纺织主题一手资料核查_染色与织物结构.md`。对应事实已补入染整工艺和织物结构资料，并通过资料更新接口写入网页使用的数据库，保留原文档 ID 14 和 13。片段数由 82 增为 84。回答提示词新增了工艺适用范围、延伸性与弹性回复的区分，以及不得补写资料未覆盖的微观机理等约束。后续修改本地资料文件时仍需重新导入或通过资料管理入口更新数据库，并重启服务以加载代码改动。

本轮保存的 TQ005 回答已区分一般染色因素与活性浸染的盐碱功能，TQ008 未再补写线圈旋转或伸直等微观过程。TQ004 仍出现缺少直接证据的平纹外观描述，提示词约束不能保证每次回答都忠实于资料。此次主要改善回答依据与边界，自动检索指标与初轮相同。

当前已实现关键词扩展与词项检索，可选向量混合检索，但未配置嵌入模型，也没有重排序器。下一阶段可扩充并双人标注评测集，再对比不同分块、召回数、阈值、向量模型和重排序方案，同时逐条验证答案中的引用证据。
