# Git 管理规范

## 分支与提交

- 从目标分支创建短生命周期主题分支，建议使用 `feat/`、`fix/`、`chore/` 等前缀。
- 提交保持原子性，不混入缓存、构建产物、密钥或无关改动。
- 提交信息遵循 Conventional Commits：`<type>(<scope>): <description>`。
- 常用类型包括 `feat`、`fix`、`docs`、`test`、`refactor`、`build`、`ci`、`chore`。

示例：`ci: add Python quality workflow`

## Hooks 与审查

运行以下命令安装代码检查和提交信息 Hooks：

```powershell
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

Pull Request 应保持范围单一，说明动机、主要变更与验证结果。合并前必须通过 CI 和审查；
未经协作方明确同意，不强制推送、不改写共享历史、不绕过 Hooks。
