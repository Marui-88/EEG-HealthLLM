# QA Annotations

This directory is reserved for versioned EEG-HealthBench QA annotations.

No QA JSON files are included in the current source release because the redistribution permissions for the derived annotations must be confirmed for every source dataset. Users with authorised source data can generate their local QA files with:

```bash
EEG_DATA_ROOT=/path/to/processed_eeg \
  bash ../scripts/run_build_data.sh
```

When released, expected files are `train_unified_eeg_qa.json`, `val_<task>_eeg_qa.json`, `test_<task>_eeg_qa.json`, and `unified_data_stats.json`.
