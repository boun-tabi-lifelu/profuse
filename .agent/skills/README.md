# Profuse Antigravity Skills

This directory contains [Antigravity Skills](https://codelabs.developers.google.com/getting-started-with-antigravity-skills) for the profuse project. Skills extend the AI agent's capabilities with project-specific knowledge and workflows.

## Available Skills

### 1. `profuse-dev/` - Profuse Development Patterns
**Activates when**: Working on profuse codebase (loaders, stats, CLI, training, baselines, evaluation, testing)

**Comprehensive Coverage**:
- ✅ Core architecture (dataset management, stats caching, CLI patterns)
- ✅ GO ontology handling and propagation
- ✅ Hydra configuration system (train, baseline, inference)
- ✅ Model architectures (encoders, fusion, baselines, prediction heads)
- ✅ Evaluation system (CAFA metrics, plotting, validation)
- ✅ Testing patterns (pytest, fixtures, integration tests)
- ✅ PyTorch Lightning training workflows

**Included Documentation**:
- `SKILL.md` - Main skill with all patterns and constraints
- `references/architecture.md` - System architecture and data flow
- `references/hydra_configuration.md` - Complete Hydra config guide
- `references/testing_patterns.md` - Testing best practices
- `examples/stats_refactoring.md` - Refactoring pattern example
- `examples/adding_baseline.md` - Step-by-step baseline implementation

### 2. `git-commit-helper/` - Commit Message Formatter
**Activates when**: Code changes are complete, task is finished, or user asks to review

**Provides**:
- Conventional Commits format guidance
- Profuse-specific scope conventions (`cli`, `stats`, `dataset`, `loaders`, `ontology`, `benchmarks`)
- Message structure templates
- Examples for different change types (feat, fix, refactor, docs, test, etc.)

## Using These Skills

Skills are automatically loaded by Antigravity when relevant to your task. You can also explicitly reference them in prompts.

### Automatic Activation

The `profuse-dev` skill activates when you:
- Add or modify dataset loaders
- Work with benchmark statistics
- Refactor CLI commands
- Configure training with Hydra
- Implement or modify models/encoders
- Add baseline methods
- Work with evaluation metrics
- Write or modify tests

The `git-commit-helper` skill activates when:
- Code changes are complete
- You ask to review changes
- A task is marked as done

### Explicit Usage

```markdown
# In your prompts
"Following the profuse-dev skill patterns, add a new baseline method..."
"Use the Hydra configuration guide to set up a training sweep..."
"Generate a commit message using git-commit-helper for these changes"
```

## Skill Contents

### profuse-dev/

```
profuse-dev/
├── SKILL.md                          # Main skill (9 sections)
│   ├── System Overview
│   ├── Core Architecture (8 subsystems)
│   ├── Common Development Tasks
│   ├── File Organization
│   ├── Design Patterns
│   ├── Constraints
│   ├── After Completing Work
│   ├── Quick Reference
│   └── References
├── references/
│   ├── architecture.md               # Data flow, module responsibilities
│   ├── hydra_configuration.md        # Complete Hydra guide
│   └── testing_patterns.md           # pytest patterns
└── examples/
    ├── stats_refactoring.md          # CLI to stats_cache pattern
    └── adding_baseline.md            # Baseline implementation guide
```

### git-commit-helper/

```
git-commit-helper/
└── SKILL.md                          # Commit message formatting
    ├── Conventional Commits format
    ├── Profuse scopes
    ├── Message structure guidelines
    └── Examples for each type
```

## Quick Start

### For New Contributors

1. Read `profuse-dev/SKILL.md` for overall architecture
2. Check `references/architecture.md` for data flow
3. Review `references/hydra_configuration.md` before training
4. Use `examples/` for specific implementation patterns

### For Common Tasks

| Task | Reference |
|------|-----------|
| Add dataset loader | `profuse-dev/SKILL.md` → "Adding a New Dataset Loader" |
| Add baseline method | `examples/adding_baseline.md` |
| Refactor CLI code | `examples/stats_refactoring.md` |
| Configure training | `references/hydra_configuration.md` |
| Write tests | `references/testing_patterns.md` |
| Review architecture | `references/architecture.md` |

## Contributing to Skills

When adding or updating skills:

1. **Keep SKILL.md focused**: Main patterns and constraints
2. **Add details to references/**: In-depth guides and explanations
3. **Provide examples/**: Concrete, step-by-step implementations
4. **Update this README**: Keep index current
5. **Test with agent**: Verify skill activates correctly

## Learn More

- [Antigravity Skills Documentation](https://codelabs.developers.google.com/getting-started-with-antigravity-skills)
- [Conventional Commits](https://www.conventionalcommits.org/)
- [Hydra Documentation](https://hydra.cc/)
- [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)
- [Profuse Main Documentation](file:///Users/omerozanmart/Desktop/profuse/docs/_build/html/index.html)
