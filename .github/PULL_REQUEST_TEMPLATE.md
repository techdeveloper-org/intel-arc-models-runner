## What this changes

<!-- One paragraph. State the problem first, then what you changed. -->

Closes #

## Type

- [ ] fix (behaviour was wrong)
- [ ] feat (new capability)
- [ ] perf (measurable speed, memory or power change)
- [ ] docs
- [ ] test / build

## Verification

<!-- Commands you ran and what they printed. Copy the summary line, not a screenshot. -->

- [ ] `python -m pytest -m "not hardware" -q`
- [ ] `python scripts/check_docs_sync.py`
- [ ] `python scripts/check_delivery_docs.py`
- [ ] `python scripts/validate_bench_json.py`

Hardware-marked tests are reported as **not run** when skipped, never as passed:

- Hardware tests run? yes / no (which device)
- If a new test fails without your change, paste the failure.

## Numbers

<!-- Delete if not applicable. Every number needs a source: a committed result file, a stated
     formula, or "not measured". Never an estimate presented as a measurement. -->

| Metric | Before | After | Source |
|:--|--|:--|:--|
|  |  |  |  |

## Not done

<!-- What this PR deliberately leaves out, and what would gate it later. -->
