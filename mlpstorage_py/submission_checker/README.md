# Submission Checker

## Overview
The submission checker is a tool designed to validate submissions against specified criteria in [Rules.md]().
**TODO:** Add this link 


## Running the Submission Checker

To run the submission checker, use the following command:

```
python -m storage.mlpstorage_py.submission_checker.main --input <submissions_folder> \
            [--version v2.0] \
            [--submitters Micron]
```

### Parameters
- `--input`: Path to the submission directory
- `--version`: MLPerf storage version
- `--submitters`: Only check the submitters provided. Comma separated.



## Historical checkpoint density audit

The read-only checkpoint density audit compares strict (>4) and
inclusive (>=4) accelerator-per-host thresholds for Rule 4.6.2.

Run against a Git checkout of published benchmark results:

    python -m mlpstorage_py.submission_checker.tools.audit_checkpoint_density \
        --root /path/to/results \
        --out /path/to/audit-output

The tool reports invocation-level and workload-level classifications,
affected organizations, source commits, and input checksums. It supports
flat and historical nested checkpointing layouts.

This diagnostic does not change benchmark rules or constitute full
submission validation.
