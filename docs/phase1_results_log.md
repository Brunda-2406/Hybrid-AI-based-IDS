# Phase 1 Results Log

Internal notes — not final report language. Purpose: preserve the numbers
and reasoning behind Phase 1 so the report/paper write-up in weeks 15–16
doesn't require reconstructing this from scratch.

## 1. Dataset

- Source: CIC-IDS2017, `MachineLearningCSV.zip` (CICFlowMeter-processed
  flow CSVs, not raw PCAPs)
- Subsets used: `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`,
  `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
- Combined raw: 512,212 rows, 80 columns
- Note: this version (MachineLearningCSV, not GeneratedLabelledFlows)
  does **not** include Flow ID / Source IP / Destination IP / Timestamp
  columns — so the leaky-column drop in `preprocess.py` only removed
  `source_file`. No IP/ID-based leakage risk in this dataset version.

## 2. Preprocessing

| Step | Result |
|---|---|
| Combined raw rows | 512,212 |
| Dropped (NaN/inf) | 405 |
| Dropped (duplicates) | 76,471 |
| **Final processed rows** | **435,336** (79 columns) |

Label distribution (raw): BENIGN 225,255 / PortScan 158,930 / DDoS 128,027
Label encoding: `0 = BENIGN`, `1 = DDoS`, `2 = PortScan`

## 3. Baseline Models

Random Forest (n_estimators=100, class_weight="balanced") and XGBoost
(n_estimators=200, max_depth=6, lr=0.1), 80/20 stratified split
(random_state=42), test set = 87,068 rows.

| Model | Accuracy | Macro F1 | Misclassified (of 87,068) |
|---|---|---|---|
| Random Forest | 1.00 | 1.00 | 11 |
| XGBoost | 1.00 | 1.00 | 5 |

Confusion matrices (rows/cols = BENIGN, DDoS, PortScan):

- **RF**: `[[43323,3,0],[4,25599,0],[4,0,18135]]`
- **XGB**: `[[43323,3,0],[1,25602,0],[1,0,18138]]`

## 4. Feature Importance

- **RF top features**: Fwd Packet Length Max/Mean, Total Length of Fwd
  Packets, Subflow Fwd Bytes, Avg Fwd Segment Size — no single feature
  dominates (top ≈ 0.08 of total importance)
- **XGBoost top features**: Fwd Packet Length Max (≈0.26), Total Length
  of Fwd Packets, act_data_pkt_fwd, URG Flag Count
- Leakage check (>50% single-feature threshold): **did not fire** for
  either model — importance is distributed, not dominated by one column

## 5. Train/Test Leakage Check

- Exact duplicate rows shared between train/test: **0**
- Near-duplicate check (sampled 3,000 test rows, nearest-neighbor
  distance on standardized features): **33/3,000 (1.1%)** within 1e-6 —
  well under the 5% caution threshold
- Median nearest-neighbor distance (standardized): 0.0009

## 6. Interpretation (for report framing)

- **Why accuracy is ~100%, and why that's not a red flag here**: DDoS
  and PortScan produce flow-statistic signatures (packet-length
  extremes, flag-count patterns) that are close to trivially separable
  from BENIGN traffic. This is a known characteristic of these two
  CIC-IDS2017 subsets specifically, consistent with prior work using the
  same dataset — not unique to this pipeline.
- **Two independent checks both support this**: no dominant/leaky
  feature, and no meaningful train/test duplication. So the result is a
  real property of the data, not a pipeline artifact.
- **Framing for the report**: present this as "baseline confirms
  DDoS/PortScan separability, consistent with prior CIC-IDS2017 work,
  motivating the harder multi-class problem tackled in Phase 2" rather
  than "our model achieves near-perfect intrusion detection." The
  former is defensible under examiner questioning; the latter invites
  the "isn't 100% suspicious?" pushback.
- **Expectation-setting for Phase 2a**: Botnet, Web Attack, Brute Force,
  and Infiltration are known to be harder to separate than DDoS/PortScan.
  A drop in accuracy when multi-class classification is introduced is
  expected and should be reported as evidence the evaluation got more
  rigorous, not as a regression.

## 7. Open items before final write-up

- [ ] Cite the CIC-IDS2017 dataset paper (now added to literature
      survey as reference [18]) in the Phase 1 methodology section too
- [ ] Decide whether to also report ROC/AUC plots in the report or just
      reference them as supplementary figures (already saved to
      `reports/`)
- [ ] Once Phase 2a multi-class results exist, come back and add a
      direct accuracy comparison table (binary DDoS/PortScan vs.
      multi-class) to make the "harder problem" narrative concrete
