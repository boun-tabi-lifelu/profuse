# Profuse Antigravity Skills

This directory contains [Antigravity Skills](https://codelabs.developers.google.com/getting-started-with-antigravity-skills) for the profuse project. Skills extend the AI agent's capabilities with project-specific knowledge and workflows.

## Available Skills

### 1. `profuse-dev/` - Profuse Development Patterns
**Activates when**: Working on profuse codebase (loaders, stats, CLI, ontology)

**Provides**:
- Core architecture principles (delegation, metadata storage, caching)
- Dataset management patterns (ProteinDatasetManager, loader registration)
- Statistics computation guidelines (stats_cache.py, helper functions)
- CLI patterns and formatting conventions
- GO ontology handling best practices

**References**:
- `references/architecture.md` - System architecture overview
- `examples/stats_refactoring.md` - Refactoring pattern examples

### 2. `git-commit-helper/` - Commit Message Formatter
**Activates when**: Code changes are complete, task is finished, or user asks to review

**Provides**:
- Conventional Commits format guidance
- Profuse-specific scope conventions
- Message structure templates
- Examples for different change types

## Using These Skills

Skills are automatically loaded by Antigravity when relevant to your task. You can also explicitly reference them:

```
"Following the profuse-dev skill patterns, refactor the CLI code..."
"Use git-commit-helper to suggest a commit message for these changes"
```

## Contributing

When adding new skills:
1. Create a directory: `.agent/skills/skill-name/`
2. Add `SKILL.md` with YAML frontmatter and instructions
3. Include `references/` or `examples/` directories as needed
4. Update this README

## Learn More

- [Antigravity Skills Documentation](https://codelabs.developers.google.com/getting-started-with-antigravity-skills)
- [Conventional Commits](https://www.conventionalcommits.org/)
