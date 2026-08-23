# EEG-HealthBench Data Card

## Scope

EEG-HealthBench harmonizes five existing EEG resources into a fixed subject-independent, closed-set generative QA benchmark. It supports five tasks: epileptic seizure detection, major depressive disorder assessment, anxiety-risk assessment, depressive-symptom risk assessment, and emotional-state assessment.

## Data sources and access

The benchmark does not redistribute raw EEG recordings. Users must obtain CHB-MIT, Mumtaz2017, the GAD-7 and PHQ-9 young-adult EEG resources, and SEED through their original providers and comply with their terms of use. Source-specific preprocessing code is supplied under `preprocess/`.

## Released annotation format

When QA annotations are released, each JSON record will contain a route, dataset identifier, task identifier, label, closed-set conversation, and a portable relative EEG path or indexed reference. Raw samples, absolute machine paths, participant-identifying metadata, and intermediate EEG arrays are excluded.

## Processing and evaluation

Dataset-specific preprocessing harmonizes the signal representation needed by each task. The task-level train/validation/test protocol is subject-independent. Normalization statistics are estimated from training data only. The expected sample counts, signal configurations, and label mappings are defined in `benchmark_spec.json`.

## Limitations

The five source datasets differ in acquisition protocols, populations, hardware, channel configurations, sampling rates, labels, and supervision units. The benchmark is intended for research evaluation and does not establish clinical utility or generalization to new sites, devices, or populations.

## Versioning

This repository contains the benchmark specification and construction code. Any future public QA annotation release must be versioned, accompanied by checksums, and linked to the corresponding code release.
