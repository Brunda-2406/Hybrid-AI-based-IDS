"""
Phase 2d — Streamlit dashboard.

Run with: streamlit run dashboard_app.py

Design note: scoring is done in ONE batch call per data source (fast —
the autoencoder and classifier both predict efficiently on a batch),
then the "live replay" animates by revealing already-scored rows one at
a time. This is both faster and simpler than re-scoring per animation
frame, and still gives the "watching it happen" feel for a demo.
"""
import time

import pandas as pd
import streamlit as st

import dashboard_data as dd

st.set_page_config(page_title="Hybrid IDS Risk Dashboard", layout="wide")

SEVERITY_COLORS = {"Low": "#2ca02c", "Medium": "#ff9800", "High": "#d62728", "Critical": "#8b0000"}


@st.cache_resource
def get_network_model():
    return dd.load_network_model()


@st.cache_resource
def get_autoencoder():
    return dd.load_autoencoder()


@st.cache_data
def get_scored_network_replay(n_events: int):
    model, feature_columns = get_network_model()
    sample = dd.load_network_replay_sample(n_events=n_events)
    return dd.score_network_replay(sample, model, feature_columns)


@st.cache_data
def get_scored_cloud_log_replay(n_events: int):
    model, prep = get_autoencoder()
    sample = dd.load_cloud_log_replay_data(n_events=n_events)
    return dd.score_cloud_log_replay(sample, model, prep)


def severity_badge(severity: str, borderline: bool) -> str:
    color = SEVERITY_COLORS.get(severity, "#999999")
    badge = f"<span style='background-color:{color}; color:white; padding:2px 8px; border-radius:4px; font-weight:bold'>{severity}</span>"
    if borderline:
        badge += " <span style='color:#888; font-size:0.85em'>(borderline — review recommended)</span>"
    return badge


# --------------------------- Sidebar -----------------------------------------

st.sidebar.title("Hybrid IDS Dashboard")
availability = dd.models_available()

missing = [k for k, v in availability.items() if not v]
if missing:
    st.sidebar.warning(f"Missing artifacts: {', '.join(missing)}. Run the corresponding training script first.")

page = st.sidebar.radio(
    "Section",
    ["Live Monitor", "Live Replay", "Overview", "Model Performance", "Risk Scoring Explainer", "Fusion Demo"],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Network flow replay uses shuffled real flows (CIC-IDS2017's Timestamp "
    "column was dropped as a leaky feature in Phase 1, so there's no real "
    "chronological order to replay). Cloud log replay uses REAL timestamps "
    "and a genuine time-based test period — this is the more realistic "
    "'live' demo."
)


# --------------------------- Live Replay page --------------------------------

if page == "Live Monitor":
    st.title("Live Monitor")
    st.markdown(
        "This page watches for events sent by **`attack_injector.py`**, run from this machine "
        "or a genuinely different physical machine on the same network. Each incoming event is "
        "scored through the real trained models the instant it arrives."
    )

    with st.expander("How to send a real attack to this dashboard right now", expanded=True):
        st.markdown(
            "**1.** In a separate terminal on THIS machine, run:\n"
            "```\npython live_feed_server.py\n```\n"
            "**2.** Find this machine's local IP (Windows: `ipconfig`, look for IPv4 Address).\n\n"
            "**3.** From this machine OR another machine on the same network, run:\n"
            "```\npython attack_injector.py --target <this-machine-ip> --port 8765 "
            "--type network --attack-class Botnet --count 3 --delay 2\n```\n"
            "**4.** Click **Start Monitoring** below and watch it arrive."
        )

    from risk_scoring import recommended_action

    if "live_monitor_last_count" not in st.session_state:
        st.session_state.live_monitor_last_count = 0
    if "live_monitor_log" not in st.session_state:
        st.session_state.live_monitor_log = []
    if "live_monitor_score_history" not in st.session_state:
        st.session_state.live_monitor_score_history = []

    col_a, col_b = st.columns([1, 1])
    monitor_duration = col_a.slider("Monitor for how many seconds", 5, 120, 30)
    poll_interval = col_b.slider("Check for new events every (seconds)", 0.2, 2.0, 0.5)

    attack_path_placeholder = st.empty()
    event_detail_placeholder = st.empty()

    st.markdown("#### Risk heartbeat")
    st.caption("Running risk score across all events this session — spikes mean something was flagged; a flat low line means quiet traffic.")
    heartbeat_placeholder = st.empty()

    st.markdown("#### Most urgent right now")
    priority_placeholder = st.empty()

    st.markdown("#### Recent events (most recent first)")
    log_placeholder = st.empty()

    PULSE_CSS = """
    <style>
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(214,39,40,0.6); }
        70% { box-shadow: 0 0 0 14px rgba(214,39,40,0); }
        100% { box-shadow: 0 0 0 0 rgba(214,39,40,0); }
    }
    .pulse-box { animation: pulse 1.4s infinite; border-radius: 10px; padding: 14px; background-color: #8b0000; color: white; }
    .calm-box { border-radius: 10px; padding: 14px; background-color: #2ca02c; color: white; }
    </style>
    """
    st.markdown(PULSE_CSS, unsafe_allow_html=True)

    def render_attack_path(stage: str):
        stages = ["Attacker", "Network / Logs", "Detection Model", "Risk Score"]
        cols = attack_path_placeholder.columns(len(stages))
        for name, col in zip(stages, cols):
            active = (name == stage)
            style = (
                "background-color:#d62728; color:white; font-weight:bold; "
                "padding:14px; border-radius:8px; text-align:center; transform:scale(1.08);"
                if active else
                "background-color:#eeeeee; color:#555; padding:14px; border-radius:8px; text-align:center;"
            )
            icon = {"Attacker": "🖥️", "Network / Logs": "📡", "Detection Model": "🧠", "Risk Score": "⚠️"}[name]
            col.markdown(f"<div style='{style}'>{icon}<br>{name}</div>", unsafe_allow_html=True)

    def render_priority_panel():
        """Among everything seen this session, surface the single highest-
        risk UNADDRESSED event — this is the actual point of risk scoring:
        not just flagging everything, but telling the analyst what to look
        at FIRST when several things have happened."""
        if not st.session_state.live_monitor_log:
            priority_placeholder.info("No events yet — nothing to triage.")
            return

        top = max(st.session_state.live_monitor_log, key=lambda e: e["risk_score"])
        action = recommended_action(top["severity"], top.get("borderline", False))
        box_class = "pulse-box" if top["severity"] in ("Critical", "High") else "calm-box"

        priority_placeholder.markdown(
            f"<div class='{box_class}'>"
            f"<b>{top['detected'] or 'Unclassified'}</b> from {top['source']} — "
            f"risk score {top['risk_score']} ({top['severity']})<br>"
            f"<b>Recommended action:</b> {action}"
            f"</div>",
            unsafe_allow_html=True,
        )

    render_attack_path("")
    render_priority_panel()

    if st.button("🧹 Clear session history (start fresh for a demo)"):
        # Non-destructive: set the read position to the CURRENT end of the
        # feed file (rather than 0, which would re-read every old event
        # from earlier test runs) and wipe only the in-memory display
        # history. Nothing in live_feed.jsonl is deleted.
        _, current_total = dd.read_live_feed_events(0)
        st.session_state.live_monitor_last_count = current_total
        st.session_state.live_monitor_log = []
        st.session_state.live_monitor_score_history = []
        heartbeat_placeholder.empty()
        render_priority_panel()
        st.success("Session history cleared. Only events received from now on will appear.")

    if st.button("▶ Start Monitoring", type="primary"):
        if not (availability["network_model"] or availability["autoencoder"]):
            st.error("No trained models found — run train_final_model.py and/or train_anomaly_detector.py first.")
        else:
            network_model, feature_cols = get_network_model() if availability["network_model"] else (None, None)
            ae_model, prep = get_autoencoder() if availability["autoencoder"] else (None, None)

            start_time = time.time()
            status_placeholder = st.empty()

            while time.time() - start_time < monitor_duration:
                new_events, new_count = dd.read_live_feed_events(st.session_state.live_monitor_last_count)
                st.session_state.live_monitor_last_count = new_count

                if new_events:
                    for evt in new_events:
                        render_attack_path("Attacker")
                        time.sleep(0.3)
                        render_attack_path("Network / Logs")
                        time.sleep(0.3)
                        render_attack_path("Detection Model")
                        time.sleep(0.3)

                        if evt.get("event_category") == "network" and network_model is not None:
                            result = dd.score_live_network_event(evt, network_model, feature_cols)
                            detail = (
                                f"**Source:** {result['source_addr']}  \n"
                                f"**True label:** {result['true_label']}  \n"
                                f"**Predicted:** {result['detected_type']} (confidence {result['confidence']:.2f})  \n"
                                + severity_badge(result["severity"], result["borderline"])
                            )
                        elif evt.get("event_category") == "cloud_log" and ae_model is not None:
                            result = dd.score_live_log_event(evt, ae_model, prep)
                            detail = (
                                f"**Source:** {result['source_addr']}  \n"
                                f"**True label:** {result['true_label']}  \n"
                                f"**Inferred:** {result['detected_type']} — flagged: {result['flagged']}  \n"
                                + severity_badge(result["severity"], result["borderline"])
                            )
                        else:
                            detail = "Received an event but the required model isn't loaded — skipping."
                            result = None

                        render_attack_path("Risk Score")
                        event_detail_placeholder.markdown(detail, unsafe_allow_html=True)

                        if result is not None:
                            st.session_state.live_monitor_log.insert(0, {
                                "received_at": result.get("received_at", ""),
                                "source": result.get("source_addr", ""),
                                "true_label": result.get("true_label", ""),
                                "detected": result.get("detected_type", ""),
                                "risk_score": result.get("risk_score", 0.0),
                                "severity": result.get("severity", ""),
                                "borderline": result.get("borderline", False),
                            })
                            st.session_state.live_monitor_score_history.append(result.get("risk_score", 0.0))

                        heartbeat_placeholder.line_chart(pd.Series(st.session_state.live_monitor_score_history, name="risk_score"))
                        render_priority_panel()
                        log_placeholder.dataframe(pd.DataFrame(st.session_state.live_monitor_log[:15]), use_container_width=True)
                        time.sleep(0.5)
                else:
                    status_placeholder.caption(f"Listening... no new events ({int(monitor_duration - (time.time() - start_time))}s remaining)")
                    time.sleep(poll_interval)

            status_placeholder.success("Monitoring window ended. Click Start Monitoring again to continue watching.")


elif page == "Live Replay":
    st.title("Live Replay")

    source = st.radio("Data source", ["Cloud Logs (real timestamps)", "Network Flows (shuffled)"], horizontal=True)
    n_events = st.slider(
        "Number of events to replay", 50, 2000, 300, step=50,
        help="Cloud log anomalies are rare (~0.4%) — a larger window increases the chance of seeing a real one.",
    )
    speed = st.slider("Playback speed (seconds between events)", 0.0, 0.5, 0.05, step=0.01)

    if st.button("▶ Run Replay", type="primary"):
        if source.startswith("Cloud"):
            if not (availability["autoencoder"] and availability["cloud_log_data"]):
                st.error("Autoencoder or cloud log data not found — run generate_cloud_logs.py and train_anomaly_detector.py first.")
            else:
                results = get_scored_cloud_log_replay(n_events)
                table_placeholder = st.empty()
                chart_placeholder = st.empty()
                alert_placeholder = st.empty()

                running_scores = []
                for i in range(len(results)):
                    row = results.iloc[i]
                    running_scores.append(row["risk_score"])

                    if row["flagged"]:
                        alert_placeholder.markdown(
                            f"**Event {i}** — `{row['event_type']}` from `{row['user_id']}` — "
                            f"inferred: **{row['inferred_type']}** — "
                            + severity_badge(row["severity"], row["borderline"]),
                            unsafe_allow_html=True,
                        )
                    else:
                        alert_placeholder.markdown(f"Event {i} — `{row['event_type']}` — normal, not flagged.")

                    table_placeholder.dataframe(results.iloc[max(0, i - 9):i + 1], use_container_width=True)
                    chart_placeholder.line_chart(pd.Series(running_scores, name="risk_score"))
                    time.sleep(speed)

                st.success(f"Replay complete. {results['flagged'].sum()} events flagged out of {len(results)}.")
        else:
            if not availability["network_model"]:
                st.error("Final network model not found — run train_final_model.py first.")
            else:
                results = get_scored_network_replay(n_events)
                table_placeholder = st.empty()
                chart_placeholder = st.empty()
                alert_placeholder = st.empty()

                running_scores = []
                for i in range(len(results)):
                    row = results.iloc[i]
                    running_scores.append(row["risk_score"])

                    if row["severity"] in ("High", "Critical"):
                        alert_placeholder.markdown(
                            f"**Flow {i}** — predicted **{row['predicted_class']}** "
                            f"(confidence {row['confidence']:.2f}) — " + severity_badge(row["severity"], row["borderline"]),
                            unsafe_allow_html=True,
                        )
                    else:
                        alert_placeholder.markdown(f"Flow {i} — predicted `{row['predicted_class']}`, low/medium risk.")

                    table_placeholder.dataframe(results.iloc[max(0, i - 9):i + 1], use_container_width=True)
                    chart_placeholder.line_chart(pd.Series(running_scores, name="risk_score"))
                    time.sleep(speed)

                st.success(f"Replay complete. {len(results)} flows scored.")


# --------------------------- Overview page ------------------------------------

elif page == "Overview":
    st.title("Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Network Flow Summary")
        if availability["network_model"] and availability["multiclass_data"]:
            results = get_scored_network_replay(500)
            st.metric("Flows scored", len(results))
            st.bar_chart(results["severity"].value_counts())
            st.caption(f"Accuracy in this sample: {(results['true_class'] == results['predicted_class']).mean():.1%}")
        else:
            st.info("Network model/data not available.")

    with col2:
        st.subheader("Cloud Log Summary")
        if availability["autoencoder"] and availability["cloud_log_data"]:
            results = get_scored_cloud_log_replay(2000)
            st.metric("Events scored", len(results))
            st.metric("Flagged", int(results["flagged"].sum()))
            st.bar_chart(results[results["flagged"]]["severity"].value_counts())
        else:
            st.info("Autoencoder/cloud log data not available.")


# --------------------------- Model Performance page ---------------------------

elif page == "Model Performance":
    st.title("Model Performance (Validated Results)")
    st.caption("These are the REAL k-fold cross-validation results from Phase 2a/2b — not the live demo above.")

    st.subheader("Phase 2a — Multi-class classification (final, refined)")
    phase2a = dd.load_phase2a_results()
    if phase2a is not None:
        summary = phase2a.groupby(["model", "class_name"])[["precision", "recall", "f1"]].mean().round(3)
        st.dataframe(summary, use_container_width=True)
    else:
        st.info("reports/fold_results_smote_refined.csv not found — run train_multiclass.py first.")

    st.subheader("Phase 2b — Cloud log anomaly detection")
    phase2b = dd.load_phase2b_results()
    if phase2b is not None:
        st.dataframe(phase2b, use_container_width=True)
    else:
        st.info("reports/cloud_log_anomaly_detection_aggregated.csv not found — run train_anomaly_detector.py first.")


# --------------------------- Risk Scoring Explainer page -----------------------

elif page == "Risk Scoring Explainer":
    st.title("Risk Scoring Explainer")

    from risk_scoring import LOG_SEVERITY_WEIGHTS, NETWORK_SEVERITY_WEIGHTS

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Network severity weights")
        st.bar_chart(pd.Series(NETWORK_SEVERITY_WEIGHTS))
    with col2:
        st.subheader("Cloud log severity weights")
        st.bar_chart(pd.Series(LOG_SEVERITY_WEIGHTS))

    st.markdown("---")
    st.subheader("Confidence-floor fix")
    st.markdown(
        "A low model confidence used to be able to fully suppress even the most severe "
        "attack type's score (Infiltration at 40% confidence scored the same tier as PortScan "
        "at 95% confidence). Fixed by rescaling confidence into `[0.5, 1.0]` before scoring."
    )
    floor_comparison = dd.load_confidence_floor_comparison()
    if floor_comparison is not None:
        st.dataframe(floor_comparison, use_container_width=True)
    else:
        st.info("reports/confidence_floor_before_after.csv not found — run validate_risk_weights.py first.")

    st.markdown("---")
    st.subheader("Sensitivity analysis — borderline cases")
    st.markdown(
        "18.6% of severity tier assignments are sensitive to ±15% weight perturbation. "
        "Scores within 3 points of a tier boundary are flagged **borderline** rather than trusted blindly."
    )
    sensitivity = dd.load_sensitivity_results()
    if sensitivity is not None:
        st.dataframe(sensitivity.sort_values("distance_to_nearest_boundary").head(10), use_container_width=True)
    else:
        st.info("reports/risk_sensitivity_analysis.csv not found — run validate_risk_weights.py first.")


# --------------------------- Fusion Demo page ----------------------------------

elif page == "Fusion Demo":
    st.title("Fusion Demo (Worked Example)")
    st.warning(
        "This demonstrates the INTENDED escalation logic when both detectors flag the same "
        "conceptual entity — it is NOT a literal join of Phase 2a's and Phase 2b's datasets, "
        "which are independently generated with no shared entity key."
    )

    from risk_scoring import LOG_SEVERITY_WEIGHTS, NETWORK_SEVERITY_WEIGHTS

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Network signal")
        network_class = st.selectbox("Predicted class", [c for c in NETWORK_SEVERITY_WEIGHTS if c != "BENIGN"])
        network_confidence = st.slider("Confidence", 0.0, 1.0, 0.72, 0.01)

    with col2:
        st.subheader("Cloud log signal")
        log_type = st.selectbox("Anomaly type", list(LOG_SEVERITY_WEIGHTS.keys()))
        log_threshold = st.number_input("Detection threshold", value=0.4, step=0.05)
        log_error = st.number_input("Reconstruction error", value=0.95, step=0.05)

    if st.button("Compute Fusion", type="primary"):
        result = dd.run_fusion_demo(network_class, network_confidence, log_type, log_error, log_threshold)

        c1, c2, c3 = st.columns(3)
        c1.metric("Network alone", result["network"]["risk_score"], result["network"]["severity"])
        c2.metric("Log alone", result["log"]["risk_score"], result["log"]["severity"])
        c3.metric("Fused", result["fused"]["fused_score"], result["fused"]["fused_severity"])

        st.markdown(f"**Rationale**: {result['fused']['rationale']}")
