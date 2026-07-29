切分规则：
PDF与DOC文档按照章节结构切分（overlap不同），txt按照段落切分；

RAG构建工具（增量更新）：
编码与召回工具使用本地预下载的text2vec-base-chinese与mmarco-mMiniLMv2-L12-H384-v1（Cross-Encoder）

大语言模型：deepseek-v4-flash

处理规则：
用户输入问题，先让大语言模型判断是否属于知识库内容；若属于则调用相关知识库（三个不同知识库使用collection_name区分）、不属于且不需要最新消息则让大模型给出答案，若需要最新知识则使用查询功能获取最新消息
用户对话历史保存在chat_history.db

工具：
知识库工具（用于查询专业知识）、查询工具（用于查询实时信息）
