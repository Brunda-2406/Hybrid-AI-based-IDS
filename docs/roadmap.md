# Semester Roadmap

## Weeks 1–2 — Setup
- [ ] All 4 members: clone repo, set up venv, install requirements
- [ ] Download CIC-IDS2017 subsets (start with DDoS + PortScan; add Botnet,
      Web Attack, Brute Force, Infiltration for Phase 2 multi-class work)
- [ ] Run `load_data.py` and `preprocess.py`, confirm everyone gets the
      same processed dataset shape
- [ ] Draft literature survey outline (docs/literature_survey.md)

## Weeks 3–4 — EDA + Preprocessing
- [ ] Attack distribution analysis, feature exploration (notebooks/)
- [ ] Confirm preprocessing pipeline handles all attack subsets, not just
      the first two
- [ ] Decide final feature set — document *why* any column is dropped

## Weeks 5–6 — Baselines
- [ ] Train RF + XGBoost (`train_baseline.py`)
- [ ] Full evaluation (`evaluate.py`)
- [ ] **Leakage check**: investigate whether ~99.99% accuracy holds up —
      look at feature importance, check for near-duplicate flows between
      train/test, confirm no identifier columns leaked through
- [ ] Write up Phase 1 results section

## Weeks 7–9 — Synthetic Attack Simulation (Person A)
- [ ] Apply SMOTE / imbalanced-learn to underrepresented attack classes
- [ ] Convert from binary (BENIGN vs attack) to multi-class
- [ ] Re-evaluate: does synthetic data actually improve minority-class
      recall, or just accuracy?

## Weeks 9–11 — Cloud Activity Log Simulation (Person B)
- [ ] Define a schema for simulated logs (login attempts, API requests,
      VM creation, resource allocation, admin actions)
- [ ] Generate synthetic normal + anomalous log sequences
- [ ] Anomaly detection approach (Isolation Forest / Autoencoder) — decide
      early since it affects the hybrid model design

## Weeks 11–13 — Hybrid Model + Risk Scoring (Person C)
- [ ] Combine network-traffic classifier + log-anomaly detector
- [ ] Define risk scoring formula (e.g. weighted combination of model
      confidence + attack severity + asset criticality)
- [ ] Map risk score -> severity tier -> recommended action

## Weeks 13–15 — Dashboard + Integration (Person D + all)
- [ ] Streamlit app: live-ish detection feed, attack trends, risk scores
- [ ] Integration testing — pipeline runs end-to-end from raw log to
      dashboard output
- [ ] Everyone: cross-check their module against the others' interfaces

## Weeks 15–16 — Writing
- [ ] Final report
- [ ] Paper draft (see options in project overview: survey / research /
      conference paper)
- [ ] Viva prep — each member should be able to explain the whole
      pipeline, not just their own module

## Decisions to lock in early (affects everything downstream)
1. Binary vs multi-class from the start? (Recommend: move to multi-class
   in Phase 2a before building the hybrid model, so it isn't a rework.)
2. Hybrid model architecture — RF+XGBoost+Isolation Forest is the safer
   choice for a semester timeline; CNN-LSTM/GAN only if Phase 2a-c finish
   early.
3. Dashboard: Streamlit is fastest to build and demo-friendly for a viva.
