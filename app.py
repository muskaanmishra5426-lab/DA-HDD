
import time
import pandas as pd
import streamlit as st

from src.adaptive_engine import AdaptiveEngine
from src.synthetic_scenarios import SyntheticScenarioGenerator


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="DA-HDD Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 DA-HDD")
st.subheader("Universal Adaptive Concept Drift Detection Framework")

st.caption(
    "Live Monitoring | Hybrid Drift Detection | "
    "Warning Signals | Automatic Model Adaptation"
)


# ==================================================
# ENGINE INITIALIZATION
# ==================================================

def create_engine(training_records):

    engine = AdaptiveEngine(
        buffer_size=100,
        stable_records_to_rearm=30
    )

    engine.initialize_model(
        [record[0] for record in training_records],
        [record[1] for record in training_records]
    )

    return engine


# ==================================================
# CLASSIFICATION METRICS
# ==================================================

def calculate_classification_metrics(rows):

    if not rows:
        return {}

    df = pd.DataFrame(rows)

    actual = df["Actual Label"]
    predicted = df["Prediction"]

    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    fpr = fp / (fp + tn) if (fp + tn) else 0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn
    }


# ==================================================
# WARNING EPISODE MANAGEMENT
# ==================================================

def close_warning_episode(warnings, instance, phase):

    if warnings and warnings[-1]["Status"] == "Active":

        warnings[-1]["End Instance"] = instance
        warnings[-1]["End Phase"] = phase
        warnings[-1]["Status"] = "Closed"


def build_report(rows, events, warnings, retraining_count):

    metrics = calculate_classification_metrics(rows)

    confirmed_drifts = sum(
        1 for event in events
        if event["Event"] == "confirmed_drift"
    )

    false_alarms = sum(
        1 for event in events
        if event["Event"] == "false_alarm"
    )

    warning_signals = sum(
        1 for row in rows
        if row["Hybrid Status"] == "warning"
    )

    return {
        "metrics": metrics,
        "detected_drifts": confirmed_drifts,
        "false_alarms": false_alarms,
        "retraining_count": retraining_count,
        "total_warning_signals": warning_signals,
        "total_warning_episodes": len(warnings)
    }


# ==================================================
# SYNTHETIC SIMULATION
# ==================================================

def run_simulation(scenario, delay):

    generator = SyntheticScenarioGenerator(
        threshold=5000.0
    )

    training = generator.generate_records(
        start_index=0,
        count=120,
        concept="A"
    )

    engine = create_engine(training)

    if scenario == "Sudden Drift (A to B)":

        phases = [
            {
                "name": "Stable Concept A",
                "start": 120,
                "count": 100,
                "concept": "A",
                "drift": False
            },
            {
                "name": "Sudden Drift A to B",
                "start": 220,
                "count": 150,
                "concept": "B",
                "drift": True
            },
            {
                "name": "Post-Adaptation Evaluation",
                "start": 370,
                "count": 100,
                "concept": "B",
                "drift": False
            }
        ]

    else:

        phases = [
            {
                "name": "Stable Concept A",
                "start": 120,
                "count": 100,
                "concept": "A",
                "drift": False
            },
            {
                "name": "First Drift A to B",
                "start": 220,
                "count": 150,
                "concept": "B",
                "drift": True
            },
            {
                "name": "Recovery under B",
                "start": 370,
                "count": 200,
                "concept": "B",
                "drift": False
            },
            {
                "name": "Recurring Drift B to A",
                "start": 570,
                "count": 150,
                "concept": "A",
                "drift": True
            },
            {
                "name": "Post-Adaptation Evaluation",
                "start": 720,
                "count": 100,
                "concept": "A",
                "drift": False
            }
        ]

    rows = []
    events = []
    warnings = []
    adaptations = []

    processed = 0
    retraining_count = 0
    warning_active = False

    total = sum(phase["count"] for phase in phases)

    progress = st.progress(0)
    status_box = st.empty()

    for phase in phases:

        if phase["drift"]:
            engine.start_true_drift()

        records = generator.generate_records(
            start_index=phase["start"],
            count=phase["count"],
            concept=phase["concept"]
        )

        for features, actual in records:

            result = engine.process_record(features, actual)

            prediction = result["prediction"]
            error = result["error"]
            status = result["detection"]["hybrid"]

            processed += 1
            instance = engine.instance_count

            # WARNING DETECTION

            if status == "warning" and not warning_active:

                warnings.append({
                    "Start Instance": instance,
                    "Start Phase": phase["name"],
                    "End Instance": None,
                    "End Phase": None,
                    "Status": "Active"
                })

                warning_active = True

                events.append({
                    "Instance": instance,
                    "Phase": phase["name"],
                    "Event": "Warning started"
                })

            if status == "stable" and warning_active:

                close_warning_episode(
                    warnings,
                    instance,
                    phase["name"]
                )

                warning_active = False

                events.append({
                    "Instance": instance,
                    "Phase": phase["name"],
                    "Event": "Warning ended"
                })

            # DRIFT DETECTION

            if status == "confirmed_drift":

                events.append({
                    "Instance": instance,
                    "Phase": phase["name"],
                    "Event": "confirmed_drift"
                })

            # AUTOMATIC ADAPTATION

            adaptation = result.get("adaptation")

            if adaptation is not None and adaptation.get("adapted"):

                retraining_count += 1

                adaptation_record = {
                    "Instance": instance,
                    "Phase": phase["name"],
                    "Records Used": adaptation.get("records_used", 0),
                    "Retraining Count": adaptation.get(
                        "retraining_count",
                        retraining_count
                    ),
                    "Status": "Adapted Successfully"
                }

                adaptations.append(adaptation_record)

                events.append({
                    "Instance": instance,
                    "Phase": phase["name"],
                    "Event": "Model retrained"
                })

            rows.append({
                "Instance": instance,
                "Phase": phase["name"],
                "Amount": features[0],
                "Transaction Type": features[1],
                "Actual Label": actual,
                "Prediction": prediction,
                "Error": error,
                "Hybrid Status": status
            })

            if processed % 10 == 0 or processed == total:

                progress.progress(processed / total)

                status_box.info(
                    f"Phase: {phase['name']} | "
                    f"Processed: {processed}/{total}"
                )

            if delay > 0:
                time.sleep(delay)

    if warning_active:
        close_warning_episode(
            warnings,
            engine.instance_count,
            "Simulation completed"
        )

    progress.empty()
    status_box.success("Synthetic simulation completed.")

    return {
        "source": "Synthetic",
        "scenario": scenario,
        "training_records": len(training),
        "rows": rows,
        "events": events,
        "warnings": warnings,
        "adaptations": adaptations,
        "report": build_report(
            rows,
            events,
            warnings,
            retraining_count
        )
    }


# ==================================================
# CSV ANALYSIS
# ==================================================

def run_csv_analysis(dataframe, delay):

    if dataframe is None or dataframe.empty:
        raise ValueError("Uploaded CSV file is empty.")

    dataframe = dataframe.copy()

    dataframe.columns = (
        dataframe.columns.astype(str).str.strip()
    )

    required_columns = [
        "transaction_id",
        "amount",
        "transaction_type",
        "is_fraud"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    if len(dataframe) < 30:
        raise ValueError(
            "CSV must contain at least 30 records."
        )

    dataframe["amount"] = pd.to_numeric(
        dataframe["amount"],
        errors="raise"
    )

    dataframe["is_fraud"] = pd.to_numeric(
        dataframe["is_fraud"],
        errors="raise"
    )

    dataframe["transaction_type"] = (
        dataframe["transaction_type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if not dataframe["is_fraud"].isin([0, 1]).all():
        raise ValueError(
            "is_fraud must contain only 0 or 1."
        )

    type_mapping = {
        "offline": 0,
        "online": 1
    }

    dataframe["transaction_type"] = (
        dataframe["transaction_type"].map(type_mapping)
    )

    if dataframe["transaction_type"].isna().any():
        raise ValueError(
            "transaction_type must contain online or offline."
        )

    if (dataframe["amount"] < 0).any():
        raise ValueError(
            "Amount cannot contain negative values."
        )

    dataframe = dataframe.reset_index(drop=True)

    split_index = int(len(dataframe) * 0.20)

    if split_index < 10 or split_index >= len(dataframe):
        raise ValueError(
            "Not enough records for initial training."
        )

    training_df = dataframe.iloc[:split_index]
    stream_df = dataframe.iloc[split_index:]

    if training_df["is_fraud"].nunique() < 2:
        raise ValueError(
            "Initial training data must contain both fraud "
            "and non-fraud records."
        )

    training_records = [
        (
            [float(row["amount"]), int(row["transaction_type"])],
            int(row["is_fraud"])
        )
        for _, row in training_df.iterrows()
    ]

    engine = create_engine(training_records)

    rows = []
    events = []
    warnings = []
    adaptations = []

    retraining_count = 0
    warning_active = False

    progress = st.progress(0)
    status_box = st.empty()

    total = len(stream_df)

    for _, row in stream_df.iterrows():

        features = [
            float(row["amount"]),
            int(row["transaction_type"])
        ]

        actual = int(row["is_fraud"])

        result = engine.process_record(features, actual)

        prediction = result["prediction"]
        error = result["error"]
        status = result["detection"]["hybrid"]

        instance = engine.instance_count

        # WARNING DETECTION

        if status == "warning" and not warning_active:

            warnings.append({
                "Start Instance": instance,
                "Start Phase": "CSV Stream",
                "End Instance": None,
                "End Phase": None,
                "Status": "Active"
            })

            warning_active = True

            events.append({
                "Instance": instance,
                "Phase": "CSV Stream",
                "Event": "Warning started"
            })

        if status == "stable" and warning_active:

            close_warning_episode(
                warnings,
                instance,
                "CSV Stream"
            )

            warning_active = False

            events.append({
                "Instance": instance,
                "Phase": "CSV Stream",
                "Event": "Warning ended"
            })

        # DRIFT DETECTION

        if status == "confirmed_drift":

            events.append({
                "Instance": instance,
                "Phase": "CSV Stream",
                "Event": "confirmed_drift"
            })

        # AUTOMATIC ADAPTATION

        adaptation = result.get("adaptation")

        if adaptation is not None and adaptation.get("adapted"):

            retraining_count += 1

            adaptations.append({
                "Instance": instance,
                "Phase": "CSV Stream",
                "Records Used": adaptation.get("records_used", 0),
                "Retraining Count": adaptation.get(
                    "retraining_count",
                    retraining_count
                ),
                "Status": "Adapted Successfully"
            })

            events.append({
                "Instance": instance,
                "Phase": "CSV Stream",
                "Event": "Model retrained"
            })

        rows.append({
            "Instance": instance,
            "Phase": "CSV Stream",
            "Transaction ID": row["transaction_id"],
            "Amount": features[0],
            "Transaction Type": features[1],
            "Actual Label": actual,
            "Prediction": prediction,
            "Error": error,
            "Hybrid Status": status
        })

        processed = len(rows)

        if processed % 10 == 0 or processed == total:

            progress.progress(processed / total)

            status_box.info(
                f"CSV records processed: {processed}/{total}"
            )

        if delay > 0:
            time.sleep(delay)

    if warning_active:
        close_warning_episode(
            warnings,
            engine.instance_count,
            "CSV analysis completed"
        )

    progress.empty()
    status_box.success("CSV analysis completed.")

    return {
        "source": "CSV",
        "training_records": len(training_records),
        "rows": rows,
        "events": events,
        "warnings": warnings,
        "adaptations": adaptations,
        "report": build_report(
            rows,
            events,
            warnings,
            retraining_count
        )
    }


# ==================================================
# SIDEBAR CONTROL CENTER
# ==================================================

st.sidebar.title("🎛️ Control Center")

source = st.sidebar.radio(
    "Select Data Source",
    [
        "Synthetic Simulation",
        "Upload CSV Dataset"
    ]
)

delay = st.sidebar.slider(
    "Processing Delay (seconds)",
    min_value=0.0,
    max_value=0.1,
    value=0.0,
    step=0.01
)

uploaded_file = None
scenario = None

if source == "Synthetic Simulation":

    scenario = st.sidebar.selectbox(
        "Select Experiment",
        [
            "Sudden Drift (A to B)",
            "Recurring Drift (A to B to A)"
        ]
    )

else:

    uploaded_file = st.sidebar.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    st.sidebar.caption(
        "Required columns: transaction_id, amount, "
        "transaction_type, is_fraud"
    )

start = st.sidebar.button(
    "▶ Start Processing",
    type="primary",
    use_container_width=True
)

if st.sidebar.button(
    "Reset Dashboard",
    use_container_width=True
):

    st.session_state.pop("dashboard_result", None)
    st.rerun()


# ==================================================
# RUN PROCESSING
# ==================================================

if start:

    try:

        with st.spinner("DA-HDD is processing data..."):

            if source == "Synthetic Simulation":

                result = run_simulation(
                    scenario,
                    delay
                )

            else:

                if uploaded_file is None:
                    st.error("Please upload a CSV file first.")
                    st.stop()

                dataframe = pd.read_csv(uploaded_file)

                result = run_csv_analysis(
                    dataframe,
                    delay
                )

            st.session_state["dashboard_result"] = result

    except Exception as error:

        st.error(f"Processing failed: {error}")


# ==================================================
# DISPLAY DASHBOARD
# ==================================================

result = st.session_state.get("dashboard_result")

# Clear old dashboard results from previous versions
if result is not None and (
    "adaptations" not in result
    or "training_records" not in result
):
    st.session_state.pop("dashboard_result", None)
    result = None

if result is None:

    st.info(
        "Choose a data source from Control Center "
        "and click Start Processing."
    )
else:

    report = result["report"]
    metrics = report["metrics"]

    rows_df = pd.DataFrame(result["rows"])
    events_df = pd.DataFrame(result["events"])
    warnings_df = pd.DataFrame(result["warnings"])
    adaptations_df = pd.DataFrame(result["adaptations"])

    st.divider()

    st.header("1. Performance Overview")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Accuracy",
        f"{metrics.get('accuracy', 0) * 100:.2f}%"
    )

    col2.metric(
        "Detected Drifts",
        report["detected_drifts"]
    )

    col3.metric(
        "Warning Episodes",
        report["total_warning_episodes"]
    )

    col4.metric(
        "Retrainings",
        report["retraining_count"]
    )

    col5.metric(
        "Processed Records",
        len(result["rows"])
    )

    st.caption(
        f"Data Source: {result['source']} | "
        f"Initial Training Records: {result['training_records']}"
    )

    # --------------------------------------------------
    # CLASSIFICATION METRICS
    # --------------------------------------------------

    st.header("2. Classification Metrics")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Precision",
        f"{metrics.get('precision', 0):.3f}"
    )

    col2.metric(
        "Recall",
        f"{metrics.get('recall', 0):.3f}"
    )

    col3.metric(
        "F1 Score",
        f"{metrics.get('f1_score', 0):.3f}"
    )

    col4.metric(
        "False Positive Rate",
        f"{metrics.get('false_positive_rate', 0):.3f}"
    )

    col5.metric(
        "False Alarms",
        report["false_alarms"]
    )

    # --------------------------------------------------
    # WARNING ANALYSIS
    # --------------------------------------------------

    st.header("3. Warning Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Warning Signals",
        report["total_warning_signals"]
    )

    col2.metric(
        "Warning Episodes",
        report["total_warning_episodes"]
    )

    active_warnings = (
        int((warnings_df["Status"] == "Active").sum())
        if not warnings_df.empty else 0
    )

    col3.metric(
        "Active Warning Episodes",
        active_warnings
    )

    st.caption(
        "A Warning Signal is a processed record classified as "
        "'warning'. A Warning Episode is a continuous warning period."
    )

    if not warnings_df.empty:

        st.subheader("Warning Episode Details")

        st.dataframe(
            warnings_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No warning episodes were recorded.")

    # --------------------------------------------------
    # DRIFT DETECTION DETAILS
    # --------------------------------------------------

    st.header("4. Drift Detection Details")

    status_counts = (
        rows_df["Hybrid Status"]
        .value_counts()
        .reindex(
            ["stable", "warning", "confirmed_drift"],
            fill_value=0
        )
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Stable Records", int(status_counts["stable"]))

    col2.metric("Warning Records", int(status_counts["warning"]))

    col3.metric(
        "Confirmed Drift Records",
        int(status_counts["confirmed_drift"])
    )

    st.subheader("Hybrid Detector Status Distribution")

    status_chart = pd.DataFrame({
        "Hybrid Status": status_counts.index,
        "Records": status_counts.values
    })

    st.bar_chart(
        status_chart.set_index("Hybrid Status")
    )

    st.subheader("Drift Event Log")

    drift_events = [
        event for event in result["events"]
        if event["Event"] in [
            "confirmed_drift",
            "false_alarm"
        ]
    ]

    if drift_events:

        st.dataframe(
            pd.DataFrame(drift_events),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No confirmed drift events were recorded.")

    # --------------------------------------------------
    # AUTOMATIC ADAPTATION
    # --------------------------------------------------

    st.header("5. Automatic Adaptation")

    st.metric(
        "Successful Adaptation Events",
        len(result["adaptations"])
    )

    if not adaptations_df.empty:

        st.success(
            "Automatic adaptation events were recorded."
        )

        st.dataframe(
            adaptations_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No automatic adaptation was triggered "
            "during this run."
        )

    # --------------------------------------------------
    # RETRAINING RESULTS
    # --------------------------------------------------

    st.header("6. Retraining Results")

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Retraining Events",
        report["retraining_count"]
    )

    col2.metric(
        "Adaptation Records",
        len(result["adaptations"])
    )

    if not adaptations_df.empty:

        st.dataframe(
            adaptations_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No retraining events available.")

    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------

    st.header("7. Confusion Matrix")

    if metrics:

        matrix = pd.DataFrame(
            [
                [
                    metrics["true_negative"],
                    metrics["false_positive"]
                ],
                [
                    metrics["false_negative"],
                    metrics["true_positive"]
                ]
            ],
            index=["Actual Non-Fraud", "Actual Fraud"],
            columns=["Predicted Non-Fraud", "Predicted Fraud"]
        )

        st.dataframe(
            matrix,
            use_container_width=True
        )

    # --------------------------------------------------
    # COMPLETE EVENT LOG
    # --------------------------------------------------

    st.header("8. Complete System Event Log")

    if not events_df.empty:

        st.dataframe(
            events_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No system events recorded.")

    # --------------------------------------------------
    # TRANSACTION RESULTS
    # --------------------------------------------------

    st.header("9. Transaction Processing Results")

    st.caption(
        f"Showing first 100 of {len(rows_df)} processed records."
    )

    st.dataframe(
        rows_df.head(100),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # DOWNLOAD RESULTS
    # --------------------------------------------------

    st.header("10. Download Reports")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.download_button(
            "Download Transaction Results",
            data=rows_df.to_csv(index=False).encode("utf-8"),
            file_name="DA_HDD_results.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:

        st.download_button(
            "Download Event Log",
            data=events_df.to_csv(index=False).encode("utf-8"),
            file_name="DA_HDD_events.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col3:

        st.download_button(
            "Download Warning Report",
            data=warnings_df.to_csv(index=False).encode("utf-8"),
            file_name="DA_HDD_warnings.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.divider()

    st.caption(
        "DA-HDD | Adaptive Concept Drift Detection Framework | "
        "Prototype Dashboard"
    )
st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <h4>DA-HDD</h4>
        <p>Created & Developed by <b>Muskaan Mishra</b></p>
        <p>Adaptive Concept Drift Detection Framework</p>
    </div>
    """,
    unsafe_allow_html=True
)