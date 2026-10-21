"""
Phase 2d — Streamlit dashboard.

Run with: streamlit run dashboard_app.py

Design note: scoring is done in ONE batch call per data source (fast —
the autoencoder and classifier both predict efficiently on a batch),
then the "live replay" animates by revealing already-scored rows one at
a time. This is both faster and simpler than re-scoring per animation
frame, and still gives the "watching it happen" feel for a demo.

Visual layer: all CSS / HTML components / Plotly figures live in
ui_theme.py; the dark theme is in .streamlit/config.toml. Nothing in the
visual layer touches scoring or data.
"""
import time

import pandas as pd
import streamlit as st

import dashboard_data as dd
import ui_theme as ui

st.set_page_config(page_title="Hybrid IDS Risk Dashboard", page_icon="🛡️", layout="wide")
ui.inject_global_css()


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
    return ui.severity_pill(severity, borderline)


# --------------------------- Sidebar -----------------------------------------

ui.sidebar_brand()
availability = dd.models_available()

missing = [k for k, v in availability.items() if not v]
if missing:
    st.sidebar.warning(f"Missing artifacts: {', '.join(missing)}. Run the corresponding training script first.")

PAGE_ICONS = {
    "Live Monitor": "📡", "Live Replay": "⏯️", "Overview": "📊",
    "Model Performance": "🎯", "Risk Scoring Explainer": "⚖️", "Fusion Demo": "🔗",
}
page = st.sidebar.radio(
    "Section",
    list(PAGE_ICONS),
    format_func=lambda p: f"{PAGE_ICONS[p]}  {p}",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Network flow replay uses shuffled real flows (CIC-IDS2017's Timestamp "
    "column was dropped as a leaky feature in Phase 1, so there's no real "
    "chronological order to replay). Cloud log replay uses REAL timestamps "
    "and a genuine time-based test period — this is the more realistic "
    "'live' demo."
)


# --------------------------- Live Monitor page --------------------------------

if page == "Live Monitor":
    ui.hero(
        "Live Monitor",
        "Watches for events sent by <b>attack_injector.py</b>, the phone remote, or the "
        "<b>mock cloud console</b>. Each incoming event is scored through the real trained "
        "models the instant it arrives.",
        chip="REAL-TIME SCORING",
    )

    with st.expander("How to send a real attack to this dashboard right now", expanded=True):
        st.markdown(
            "**1.** In a separate terminal on THIS machine, run:\n"
            "```\npython live_feed_server.py\n```\n"
            "**2.** Find this machine's local IP (Windows: `ipconfig`, look for IPv4 Address).\n\n"
            "**3.** From this machine OR another machine on the same network, run:\n"
            "```\npython attack_injector.py --target <this-machine-ip> --port 8765 "
            "--type network --attack-class Botnet --count 3 --delay 2\n```\n"
            "**Or** open `http://<this-machine-ip>:8765/console` on any device and perform the "
            "actions by hand (login, download, admin panel, launch VM).\n\n"
            "**4.** Click **Start Monitoring** below and watch it arrive."
        )

    from risk_scoring import recommended_action

    if "live_monitor_last_count" not in st.session_state:
        st.session_state.live_monitor_last_count = 0
    if "live_monitor_log" not in st.session_state:
        st.session_state.live_monitor_log = []
    if "live_monitor_score_history" not in st.session_state:
        st.session_state.live_monitor_score_history = []
    if "live_monitor_render_n" not in st.session_state:
        st.session_state.live_monitor_render_n = 0

    def next_key(prefix: str) -> str:
        # Unique key per redraw so Plotly charts redrawn inside the loop never collide.
        st.session_state.live_monitor_render_n += 1
        return f"{prefix}_{st.session_state.live_monitor_render_n}"

    col_a, col_b = st.columns([1, 1])
    monitor_duration = col_a.slider("Monitor for how many seconds", 5, 120, 30)
    poll_interval = col_b.slider("Check for new events every (seconds)", 0.2, 2.0, 0.5)

    kpi_placeholder = st.empty()
    attack_path_placeholder = st.empty()

    left, right = st.columns([3, 2])
    with left:
        event_detail_placeholder = st.empty()
    with right:
        gauge_placeholder = st.empty()

    st.markdown("#### Risk heartbeat")
    st.caption("Running risk score across all events this session — spikes mean something was flagged; a flat low line means quiet traffic.")
    heartbeat_placeholder = st.empty()

    st.markdown("#### Most urgent right now")
    priority_placeholder = st.empty()

    st.markdown("#### Recent events (most recent first)")
    feed_placeholder = st.empty()
    with st.expander("Full event table"):
        table_placeholder = st.empty()

    def render_kpis():
        log = st.session_state.live_monitor_log
        total = len(log)
        urgent = sum(1 for e in log if e["severity"] in ("High", "Critical"))
        peak = max((e["risk_score"] for e in log), default=0)
        peak_sev = ui.severity_for(peak) if total else "—"
        last = log[0]["received_at"] if total and log[0].get("received_at") else "—"
        kpi_placeholder.markdown(
            ui.kpi_cards_html([
                ("Events scored", total, "this session", ui.ACCENT),
                ("High / Critical alerts", urgent, "need attention" if urgent else "all quiet",
                 ui.SEV_COLORS["Critical"] if urgent else ui.SEV_COLORS["Low"]),
                ("Peak risk", peak, peak_sev, ui.SEV_COLORS.get(peak_sev, ui.ACCENT2)),
                ("Last event", last, "received at", ui.ACCENT2),
            ]),
            unsafe_allow_html=True,
        )

    def render_attack_path(stage: str):
        attack_path_placeholder.markdown(ui.pipeline_html(stage), unsafe_allow_html=True)

    def render_heartbeat():
        heartbeat_placeholder.plotly_chart(
            ui.heartbeat_figure(st.session_state.live_monitor_score_history),
            **ui.chart_kw(next_key("heartbeat")),
        )

    def render_feed_and_table():
        log = st.session_state.live_monitor_log
        feed_placeholder.markdown(ui.feed_html(log), unsafe_allow_html=True)
        if log:
            table_placeholder.dataframe(pd.DataFrame(log[:15]), **ui.STRETCH)
        else:
            table_placeholder.empty()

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
        priority_placeholder.markdown(ui.alert_panel_html(top, action), unsafe_allow_html=True)

    def render_gauge(score):
        gauge_placeholder.plotly_chart(ui.gauge_figure(score), **ui.chart_kw(next_key("gauge")))

    render_kpis()
    render_attack_path("")
    render_gauge(st.session_state.live_monitor_log[0]["risk_score"] if st.session_state.live_monitor_log else 0)
    render_heartbeat()
    render_priority_panel()
    render_feed_and_table()

    if st.button("🧹 Clear session history (start fresh for a demo)"):
        # Non-destructive: set the read position to the CURRENT end of the
        # feed file (rather than 0, which would re-read every old event
        # from earlier test runs) and wipe only the in-memory display
        # history. Nothing in live_feed.jsonl is deleted.
        _, current_total = dd.read_live_feed_events(0)
        st.session_state.live_monitor_last_count = current_total
        st.session_state.live_monitor_log = []
        st.session_state.live_monitor_score_history = []
        render_kpis()
        render_gauge(0)
        render_heartbeat()
        render_priority_panel()
        render_feed_and_table()
        event_detail_placeholder.empty()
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
                            detail_rows = [
                                ("Source", result["source_addr"]),
                                ("True label", result["true_label"]),
                                ("Predicted", f"{result['detected_type']} (confidence {result['confidence']:.2f})"),
                            ]
                        elif evt.get("event_category") == "cloud_log" and ae_model is not None:
                            result = dd.score_live_log_event(evt, ae_model, prep)
                            detail_rows = [
                                ("Source", result["source_addr"]),
                                ("True label", result["true_label"]),
                                ("Inferred", f"{result['detected_type']} — flagged: {result['flagged']}"),
                            ]
                        else:
                            result = None
                            detail_rows = None

                        render_attack_path("Risk Score")
                        if result is not None:
                            event_detail_placeholder.markdown(
                                ui.event_detail_html(detail_rows, result["severity"], result["borderline"]),
                                unsafe_allow_html=True,
                            )
                        else:
                            event_detail_placeholder.warning("Received an event but the required model isn't loaded — skipping.")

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
                            render_gauge(result.get("risk_score", 0.0))

                        render_heartbeat()
                        render_kpis()
                        render_priority_panel()
                        render_feed_and_table()
                        time.sleep(0.5)
                else:
                    status_placeholder.caption(f"Listening... no new events ({int(monitor_duration - (time.time() - start_time))}s remaining)")
                    time.sleep(poll_interval)

            status_placeholder.success("Monitoring window ended. Click Start Monitoring again to continue watching.")


# --------------------------- Live Replay page --------------------------------

elif page == "Live Replay":
    ui.hero(
        "Live Replay",
        "Replays already-scored events one at a time so you can watch the detector work "
        "through a stretch of traffic.",
        chip="REPLAY",
    )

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

                    table_placeholder.dataframe(results.iloc[max(0, i - 9):i + 1], **ui.STRETCH)
                    chart_placeholder.plotly_chart(
                        ui.heartbeat_figure(running_scores, window=150),
                        **ui.chart_kw(f"replay_cloud_{i}"),
                    )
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

                    table_placeholder.dataframe(results.iloc[max(0, i - 9):i + 1], **ui.STRETCH)
                    chart_placeholder.plotly_chart(
                        ui.heartbeat_figure(running_scores, window=150),
                        **ui.chart_kw(f"replay_net_{i}"),
                    )
                    time.sleep(speed)

                st.success(f"Replay complete. {len(results)} flows scored.")


# --------------------------- Overview page ------------------------------------

elif page == "Overview":
    ui.hero("Overview", "Severity mix across the scored network flows and cloud log events.", chip="SUMMARY")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Network Flow Summary")
        if availability["network_model"] and availability["multiclass_data"]:
            results = get_scored_network_replay(500)
            accuracy = (results["true_class"] == results["predicted_class"]).mean()
            st.markdown(
                ui.kpi_cards_html([
                    ("Flows scored", len(results), "sample", ui.ACCENT),
                    ("Accuracy", f"{accuracy:.1%}", "in this sample", ui.ACCENT2),
                ]),
                unsafe_allow_html=True,
            )
            st.plotly_chart(ui.severity_bar_figure(results["severity"].value_counts(), title="Flows by severity"),
                            **ui.chart_kw("overview_net"))
        else:
            st.info("Network model/data not available.")

    with col2:
        st.subheader("Cloud Log Summary")
        if availability["autoencoder"] and availability["cloud_log_data"]:
            results = get_scored_cloud_log_replay(2000)
            flagged = int(results["flagged"].sum())
            st.markdown(
                ui.kpi_cards_html([
                    ("Events scored", len(results), "sample", ui.ACCENT),
                    ("Flagged", flagged, f"{flagged / max(len(results), 1):.1%} of events", ui.SEV_COLORS["High"]),
                ]),
                unsafe_allow_html=True,
            )
            st.plotly_chart(ui.severity_bar_figure(results[results["flagged"]]["severity"].value_counts(),
                                                   title="Flagged events by severity"),
                            **ui.chart_kw("overview_cloud"))
        else:
            st.info("Autoencoder/cloud log data not available.")


# --------------------------- Model Performance page ---------------------------

elif page == "Model Performance":
    ui.hero(
        "Model Performance",
        "The REAL k-fold cross-validation results from Phase 2a/2b — not the live demo.",
        chip="VALIDATED RESULTS",
    )

    st.subheader("Phase 2a — Multi-class classification (final, refined)")
    phase2a = dd.load_phase2a_results()
    if phase2a is not None:
        summary = phase2a.groupby(["model", "class_name"])[["precision", "recall", "f1"]].mean().round(3)
        st.dataframe(summary, **ui.STRETCH)
    else:
        st.info("reports/fold_results_smote_refined.csv not found — run train_multiclass.py first.")

    st.subheader("Phase 2b — Cloud log anomaly detection")
    phase2b = dd.load_phase2b_results()
    if phase2b is not None:
        st.dataframe(phase2b, **ui.STRETCH)
    else:
        st.info("reports/cloud_log_anomaly_detection_aggregated.csv not found — run train_anomaly_detector.py first.")


# --------------------------- Risk Scoring Explainer page -----------------------

elif page == "Risk Scoring Explainer":
    ui.hero(
        "Risk Scoring Explainer",
        "How a detection becomes a 0–100 risk score, and how that score maps to a severity tier.",
        chip="TRANSPARENT SCORING",
    )

    from risk_scoring import LOG_SEVERITY_WEIGHTS, NETWORK_SEVERITY_WEIGHTS

    st.markdown(
        ui.kpi_cards_html([
            ("Low", "0 – 24", "monitor", ui.SEV_COLORS["Low"]),
            ("Medium", "25 – 49", "review", ui.SEV_COLORS["Medium"]),
            ("High", "50 – 74", "investigate", ui.SEV_COLORS["High"]),
            ("Critical", "75 – 100", "respond now", ui.SEV_COLORS["Critical"]),
        ]),
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Network severity weights")
        st.plotly_chart(ui.weights_bar_figure(pd.Series(NETWORK_SEVERITY_WEIGHTS)),
                        **ui.chart_kw("weights_net"))
    with col2:
        st.subheader("Cloud log severity weights")
        st.plotly_chart(ui.weights_bar_figure(pd.Series(LOG_SEVERITY_WEIGHTS)),
                        **ui.chart_kw("weights_log"))

    st.markdown("---")
    st.subheader("Confidence-floor fix")
    st.markdown(
        "A low model confidence used to be able to fully suppress even the most severe "
        "attack type's score (Infiltration at 40% confidence scored the same tier as PortScan "
        "at 95% confidence). Fixed by rescaling confidence into `[0.5, 1.0]` before scoring."
    )
    floor_comparison = dd.load_confidence_floor_comparison()
    if floor_comparison is not None:
        st.dataframe(floor_comparison, **ui.STRETCH)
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
        st.dataframe(sensitivity.sort_values("distance_to_nearest_boundary").head(10), **ui.STRETCH)
    else:
        st.info("reports/risk_sensitivity_analysis.csv not found — run validate_risk_weights.py first.")


# --------------------------- Fusion Demo page ----------------------------------

elif page == "Fusion Demo":
    ui.hero("Fusion Demo", "A worked example of how the network and cloud-log signals escalate together.", chip="WORKED EXAMPLE")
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

        st.markdown(
            ui.kpi_cards_html([
                ("Network alone", result["network"]["risk_score"], result["network"]["severity"],
                 ui.SEV_COLORS.get(result["network"]["severity"], ui.ACCENT)),
                ("Log alone", result["log"]["risk_score"], result["log"]["severity"],
                 ui.SEV_COLORS.get(result["log"]["severity"], ui.ACCENT)),
                ("Fused", result["fused"]["fused_score"], result["fused"]["fused_severity"],
                 ui.SEV_COLORS.get(result["fused"]["fused_severity"], ui.ACCENT2)),
            ]),
            unsafe_allow_html=True,
        )

        st.markdown(f"**Rationale**: {result['fused']['rationale']}")