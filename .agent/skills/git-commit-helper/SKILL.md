---
name: git-commit-helper
description: >
  Automatically suggest well-formatted git commit messages after completing
  development tasks. Activate when code changes have been made and a task
  is complete or when the user asks to review changes.
---

# Git Commit Message Helper

## Goal
Generate clear, descriptive commit messages that follow Conventional Commits
format and profuse project conventions.

## When to Activate
- After making code changes (file edits, new files, deletions)
- When a development task is marked complete
- When the user asks to "review changes", "wrap up", or "create a commit"
- At the end of a successful refactoring or feature implementation

## Commit Message Format

Use Conventional Commits structure:

```
<type>(<scope>): <short summary>

<detailed description - optional but recommended for complex changes>

<footer - optional, for breaking changes or issue refs>
```

### Types
- `feat`: New feature or capability
- `fix`: Bug fix
- `refactor`: Code restructuring without behavior change
- `docs`: Documentation only changes
- `test`: Adding or modifying tests
- `chore`: Maintenance tasks (deps, configs, build)
- `perf`: Performance improvements
- `style`: Code style/formatting changes

### Scope (for profuse)
Common profuse scopes:
- `cli`: CLI command changes
- `stats`: Statistics computation or caching
- `dataset`: Dataset loading or management
- `loaders`: Dataset loader functions
- `ontology`: GO ontology related
- `benchmarks`: Benchmark definitions or registry

## Instructions

1. **Analyze the conversation** to understand what changed
2. **Identify changed files** and their purposes
3. **Determine the type and scope** from the lists above
4. **Write a concise first line** (≤72 characters, ideally ≤50)
5. **Add detailed description** if:
   - Multiple files changed
   - Architectural decisions were made
   - The change affects multiple components
   - Code was significantly refactored

## Message Structure Guidelines

### First Line (Required)
- Use imperative mood: "add" not "added" or "adds"
- No period at the end
- Lowercase after the colon
- Be specific but concise

### Body (Optional but Recommended)
- Explain WHAT and WHY, not HOW (code shows how)
- Use bullet points for multiple changes
- Reference key classes, functions, or modules
- Explain design decisions or trade-offs

### Footer (Optional)
- Reference issue numbers: `Fixes #123` or `Relates to #456`
- Breaking changes: `BREAKING CHANGE: description`

## Examples

### Simple Feature
```
feat(stats): add protein count per aspect to split statistics
```

### Complex Refactoring
```
refactor(cli): move statistics calculation to stats_cache module

- Extended SplitStats with proteins_by_aspect field
- Created helper functions: compute_propagated_stats, format_aspect_distribution
- Simplified CLI code from ~140 lines to ~70 lines
- Improved modularity and caching efficiency

The CLI now delegates all heavy calculations to stats_cache.py,
following the single responsibility principle.
```

### Bug Fix
```
fix(loaders): preserve splits metadata when merging datasets

Changed from dataset.splits attribute to dataset.metadata['splits']
to ensure split information is preserved through dataset operations.
```

### Documentation
```
docs: add architecture overview to profuse-dev skill

Created SKILL.md with core principles, common tasks, and constraints
to help developers maintain consistency with established patterns.
```

## Constraints

- First line MUST be ≤72 characters (ideally ≤50)
- Use imperative mood consistently
- Focus on user-facing changes and architectural decisions
- Do NOT describe every line of code changed
- Do NOT use vague terms like "update", "change", "modify" without context
- Always provide the commit message at the end of task completion

## Output Format

When providing a commit message, format it as:

```
Suggested commit message:

```
<the actual commit message here>
```

You can copy and use:
git commit -m "<first line>" -m "<body if needed>"
```

This makes it easy for the user to copy and paste or modify as needed.
