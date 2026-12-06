## What and why

<!-- One concern per pull request. Say why the change is made, not only what it does. -->

Closes #

## Checklist

- [ ] Tests added or updated (a bug fix has a test that fails without it)
- [ ] `pytest -q` passes offline
- [ ] `import crimm` still needs only core dependencies
- [ ] Docstrings state units and whether arguments are modified in place
- [ ] Changelog fragment in `changelog.d/` for any user-visible change (see its README), or label `no-changelog` if `crimm/` changed but users will not notice
- [ ] Label `documentation` if and only if nothing but documentation changed (Macroscope skips those)
- [ ] Each Macroscope finding applied, answered, or left for the owner with a proposed solution (CONTRIBUTING, "Review and merge")
