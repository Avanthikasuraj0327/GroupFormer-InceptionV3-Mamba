# GroupFormer with Inception-v3 and Mamba

A research implementation for group activity recognition using an Inception-v3 visual backbone, GroupFormer-based spatial and temporal modeling, and a Mamba-based temporal module.

## Overview

This project explores the integration of Mamba-based temporal modeling into a GroupFormer architecture for group activity recognition.

The implementation includes:

- **Inception-v3 backbone:** Extracts visual features from input frames.
- **GroupFormer components:** Models interactions between individuals and group-level activity representations.
- **Mamba temporal module:** Applies state-space-based temporal modeling.
- **Classification heads:** Predicts individual actions and group activities.

The current Volleyball dataset configuration supports 9 individual action classes and 8 group activity classes.

## Architecture

The main components are organized as follows:

1. Input video frames are processed by the Inception-v3 backbone.
2. Extracted visual features are passed through the GroupFormer components.
3. Spatial and temporal relationships are modeled using the transformer-based modules.
4. The Mamba temporal module models temporal information.
5. The classification heads predict individual actions and group activities.

## Repository Structure

```text
GroupFormer/
├── config/
│   └── cluster_tr/
│       ├── inv3_cluster_sttr_global_w3_b3_mamba.yaml
│       ├── inv3_cluster_sttr_global_w3_b3_mamba_stage1.yaml
│       └── inv3_cluster_sttr_global_w3_b3_mamba_stage2.yaml
├── figs/
├── group/
│   ├── datasets/
│   ├── loss/
│   ├── models/
│   │   ├── backbone/
│   │   ├── head/
│   │   └── mamba_temporal.py
│   └── utils/
├── calculate_model_complexity.py
├── evaluate_test_mamba.py
├── run_hornet_groupformer_mamba_actual.py
├── submit_mamba_stage1.pbs
└── README.md
