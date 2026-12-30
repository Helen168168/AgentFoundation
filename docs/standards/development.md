# 开发规范

## 环境与依赖

- 使用 Python 3.12 和 `uv`，以 `pyproject.toml`、`uv.lock` 为唯一依赖来源。
- 初始化环境运行 `uv sync --all-groups`；执行命令统一使用 `uv run`。
- 仅添加任务必需的依赖。运行 `uv add --dev <package>` 添加开发依赖并提交锁文件。

## 开发流程

1. 从最新目标分支创建短生命周期分支。
2. 在明确边界内实现最小变更，同时编写或更新测试与文档。
3. 先执行相关测试，再执行 README 中的完整开发检查。
4. 使用 Conventional Commits 编写提交信息，通过 Pull Request 接受审查。

本地 Hook 只运行 Ruff 规范、格式和提交信息检查，以保持快速反馈；Mypy、完整测试、
覆盖率收集与构建由开发者在交付前运行，并由 CI 统一兜底。
