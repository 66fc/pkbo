# MEMORY.md

## 项目概况
- PKBO: Personal Knowledge Base Auto-Organization
- 路径: C:\Users\Leoplod\Desktop\pkbo
- CLI: `pkbo` 命令，已安装到 D:\python\Scripts\pkbo.exe
- 配置文件: C:\Users\Leoplod\.pkbo\config.yaml

## 本次工作记录
- 2026-05-06: 帮用户填写 Anthropic/DeepSeek 合作申请表
- 修复了 2 个 bug:
  1. PipelineContext 缺少 get_pending_entries() 方法 → 在 pipeline.py 中补充
  2. Anthropic SDK → OpenAI SDK + DeepSeek endpoint（base.py + pyproject.toml）
- 用 DeepSeek API 成功跑通 4 个 Agent（classify/summarize/link/dedup）
- 模型: deepseek-chat，默认 base_url: https://api.deepseek.com/v1

## 已知问题
- API Key 是 DeepSeek 的（用户自己提供）
- pyproject.toml 中 anthropic 包已替换为 openai
- config.yaml 字段名仍用 anthropic_api_keyanthropic_model（不影响功能）
