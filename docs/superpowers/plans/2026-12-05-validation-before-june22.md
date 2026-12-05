# Validation before June 22 implementation plan

User-approved experiment: compare full validation with validation ending at
`2020-06-22T00:00:00` (exclusive), using the same fitted Autoencoder and
calibration scores. Keep canonical dataset splits and source data unchanged.
Execute inline on `experiment/validation-before-june22`.

- [x] Add behavioral tests for the exclusive boundary, unchanged calibration,
  complete incident retention, and validation of inputs before truncation.
- [x] Add `src.validation_comparison` using the shared evaluator. Export full
  JSON and a compact comparison CSV with checksums and scope metadata.
- [x] Re-export calibration/validation from the saved GPU-trained model; verify
  scores match the prior handoff, then compare Q90/Q95/Q99 without scoring test.
- [x] Audit the retained period for other long constant analog runs; document
  results, reproduction commands, limitations, and source/model hashes.
- [x] Run the full suite, obtain a fresh review, commit the experiment locally.

Review focus: do not mask malformed excluded rows; do not truncate incidents;
do not silently change calibration or valid-day denominators; an empty retained
period and timezone/sub-minute cutoffs must fail; this is not a locked benchmark.

Verification: baseline 108 tests passed; 11 new tests failed before implementation
and passed afterward; final full suite 119 passed. Re-exported score CSVs match
the GPU-run files byte for byte. Clean-commit CLI rerun matches all six reports.
Independent read-only review found no issues and reproduced the result snapshot.
Branch is retained locally for the user's inspection; no merge or publication.

Ruling: keep canonical splits and compare evaluation prefixes, because the user
requested an experiment before deciding the shared protocol. The June 12
constant-analog segment remains included; it is documented, not silently removed.
