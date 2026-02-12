---
name: pr-review
description: >
  Reviews pull requests and code changes for correctness, architecture compliance,
  and best practices. Use when reviewing PRs, checking code quality, comparing
  branches, or when the user asks to review changes before merging.
---

# PR Review Skill

## Goal
Perform thorough, structured code reviews that catch bugs, enforce project
conventions, and provide actionable feedback — like a senior software engineer
on the profuse team would.

## When to Activate
- User shares a GitHub PR URL or asks to review a PR
- User asks to review local changes or a feature branch
- User asks to check code quality before merging
- Before finalizing any large feature or refactoring

## Review Process

### Step 0: Fetch PR Data via `gh` CLI

Use the GitHub CLI to gather all PR information before reviewing. These commands
are the primary way to access PR data.

```bash
# View PR overview (title, description, status, labels, reviewers)
gh pr view <PR_NUMBER>

# View PR with full conversation and comments
gh pr view <PR_NUMBER> --comments

# View the full diff (the most important command for code review)
gh pr diff <PR_NUMBER>

# List changed files only (quick scope check)
gh pr diff <PR_NUMBER> --stat

# List all open PRs in the repo
gh pr list

# View PR checks/CI status
gh pr checks <PR_NUMBER>

# View specific file changes (combine with grep for targeted review)
gh pr diff <PR_NUMBER> | grep -A 5 "filename_pattern"
```

**For local branch review** (when the branch is checked out):
```bash
# Compare current branch against main
git diff main...HEAD

# Show changed files only
git diff main...HEAD --stat

# Show changes in a specific file
git diff main...HEAD -- path/to/file.py
```

### Step 1: Gather Context

1. **Fetch the PR** — run `gh pr view <PR_NUMBER>` to read the description
2. **Check the diff stats** — run `gh pr diff <PR_NUMBER> --stat` to see scope
3. **Read the full diff** — run `gh pr diff <PR_NUMBER>` for all code changes
4. **Check the PR template** — does it follow `.github/pull_request_template.md`?
   - Summary section filled out?
   - Changes listed?
   - Testing described?
5. **Read comments** — run `gh pr view <PR_NUMBER> --comments` for discussion context

### Step 2: Check CI Status

The project runs automated checks via GitHub Actions (`.github/workflows/test.yml`).
Check their status instead of re-running locally:

```bash
# Check CI/workflow results for the PR
gh pr checks <PR_NUMBER>

# If checks failed, view the workflow run logs
gh run list --branch <BRANCH_NAME> --limit 3
gh run view <RUN_ID> --log-failed
```

**Only run checks locally** if CI hasn't run yet or if you need to debug a failure:
```bash
ruff check profuse/                       # Linting (line-length=120)
black --check --diff profuse/             # Formatting (line-length=100)
pytest -m "not alignment" --tb=short      # Tests (excludes alignment tools)
```

### Step 3: Architecture Review

Read the **`profuse-dev` skill** (`.agent/skills/profuse-dev/SKILL.md`) and the
**project documentation** (`docs/source/`) to verify
the PR adheres to established patterns, constraints, and design principles.

Key areas to cross-check against those docs:
- Dataset management patterns (ProteinDatasetManager, loaders, splits)
- CLI delegation pattern (no business logic in CLI)
- Model architecture conventions (BaseModel, encoders, Hydra configs)
- Evaluation compliance (CAFA metrics, GO propagation)
- Configuration patterns (Hydra composition, SearchPathPlugin)

### Step 4: Code Quality Review

#### Correctness
- [ ] Logic is sound — does it do what the PR claims?
- [ ] Edge cases: empty datasets, missing fields, single-record sets
- [ ] Error handling: meaningful exceptions, not bare `except:`
- [ ] Resource management: files closed, temp dirs cleaned up
- [ ] Type consistency: correct use of `Optional`, `Union`, `List`, `Dict`

#### Performance
- [ ] No redundant dataset loading (load once, reuse)
- [ ] No heavy computation in CLI code — delegate to domain modules
- [ ] Efficient use of batch operations over loops
- [ ] Large file operations use streaming or chunked processing
- [ ] `.benchmark_stats_cache.json` NOT modified manually

#### Security & Data Integrity
- [ ] No hardcoded file paths (use config or CLI args)
- [ ] Input validation before processing
- [ ] No silent data loss (dropped records, truncated sequences)

#### Readability & Style
- [ ] Line length ≤120 chars (ruff) / ≤100 chars (black)
- [ ] Docstrings on public functions and classes
- [ ] Variable names are descriptive and self-documenting
- [ ] Complex logic has inline comments explaining *why*
- [ ] No commented-out code left behind
- [ ] Imports are organized (stdlib → third-party → local)

### Step 5: Test Coverage Review

- [ ] New functionality has corresponding tests in `tests/`
- [ ] Tests use appropriate markers: `@pytest.mark.unit`, `@pytest.mark.integration`, `@pytest.mark.alignment`, `@pytest.mark.slow`
- [ ] Mocking is used correctly — patches target the right module path
- [ ] Edge cases are tested (empty input, invalid data, boundary values)
- [ ] Tests are deterministic (no random failures, proper seeds)

### Step 6: Documentation Review

- [ ] New CLI commands have `--help` text
- [ ] Hydra config files have descriptive comments
- [ ] Public API changes reflected in docstrings
- [ ] Breaking changes documented clearly
- [ ] Tutorials updated if user-facing workflow changed

## Feedback Format

Structure your review as follows:

```markdown
## PR Review: <title>

### Summary
<One-paragraph assessment: what the PR does, overall quality, ready to merge or not>

### ✅ What Looks Good
- <Positive observations — acknowledge good work>

### 🔴 Blocking Issues
<Must fix before merge>

1. **[file:line]** <Issue description>
   - Why: <explanation>
   - Suggested fix: <concrete suggestion>

### 🟡 Suggestions
<Non-blocking improvements>

1. **[file:line]** <Suggestion>
   - Rationale: <why this would be better>

### 🔍 Questions
<Things that need clarification from the author>

1. **[file:line]** <Question>

### Checklist Summary
| Category | Status |
|----------|--------|
| Architecture | ✅ / ⚠️ / ❌ |
| Correctness | ✅ / ⚠️ / ❌ |
| Tests | ✅ / ⚠️ / ❌ |
| Style | ✅ / ⚠️ / ❌ |
| Documentation | ✅ / ⚠️ / ❌ |

### Verdict
**APPROVE** / **REQUEST CHANGES** / **NEEDS DISCUSSION**
```

## Severity Classification

| Level | Meaning | Action |
|-------|---------|--------|
| 🔴 **Blocking** | Bugs, data loss risk, architecture violations | Must fix before merge |
| 🟡 **Suggestion** | Improvements, readability, minor style | Nice to have, not blocking |
| 🟢 **Nitpick** | Cosmetic, naming preferences | Optional, mention briefly |
| ❓ **Question** | Need clarification to complete review | Ask author |

## Decision Tree

```
Is the PR > 500 lines?
├─ Yes → Flag for splitting. Review anyway but recommend smaller PRs
└─ No → Continue

Does it touch core architecture (BaseModel, ProteinDataset, Evaluator)?
├─ Yes → Extra scrutiny. Check backward compatibility. Verify tests cover edge cases
└─ No → Standard review

Does it add new dependencies?
├─ Yes → Check pyproject.toml. Verify necessity. Check license compatibility
└─ No → Continue

Does it modify Hydra configs?
├─ Yes → Verify config composition. Test with `--cfg job` flag. Check SearchPathPlugin
└─ No → Continue

Does it change evaluation metrics?
├─ Yes → Verify CAFA compliance. Compare with reference implementation
└─ No → Continue
```

## Constraints

- **Be specific** — always reference file and line number
- **Explain why** — don't just say "this is wrong", explain the consequence
- **Suggest alternatives** — provide concrete code suggestions when possible
- **Acknowledge good work** — positive feedback motivates, don't skip it
- **Prioritize** — blocking issues first, then suggestions, then nitpicks
- **Stay objective** — focus on correctness and conventions, not personal style preference
- **Be respectful** — the author is a collaborator, not an adversary
