

import time

import pandas as pd
import streamlit as st

from src.adaptive_engine import AdaptiveEngine
from src.synthetic_scenarios import SyntheticScenarioGenerator


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DA-HDD Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("DA-HDD")
st.subheader(
    "Universal Adaptive Concept Drift Detection Framework"
)

st.caption(
   "Live monitoring | Hybrid drift detection | "
    "Automatic model adaptation"
)


# --------------------------------------------------
# COMMON ENGINE
# --------------------------------------------------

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


# --------------------------------------------------
# METRICS
# --------------------------------------------------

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
        if (precision + recall) else 0
    )

    fpr = fp / (fp + tn) if (fp + tn) else 0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr
    }


# --------------------------------------------------
# RESULT SUMMARY
# --------------------------------------------------

def build_report(rows, events, warnings, retraining_count):

    metrics = calculate_classification_metrics(rows)

    confirmed = sum(
        1 for event in events
        if event["Event"] == "confirmed_drift"
    )

    false_alarms = sum(
        1 for event in events
        if event["Event"] == "false_alarm"
    )

    true_warnings = sum(
        1 for item in warnings
        if item["Type"] == "True Warning"
    )

    false_warnings = sum(
        1 for item in warnings
        if item["Type"] == "False Warning"
    )

    return {
        "metrics": metrics,
        "detected_drifts": confirmed,
        "false_alarms": false_alarms,
        "retraining_count": retraining_count,
        "true_warning_episodes": true_warnings,
        "false_warning_episodes": false_warnings,
        "total_warning_episodes": len(warnings)
    }


# --------------------------------------------------
# SYNTHETIC SIMULATION
# --------------------------------------------------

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

    processed = 0
    retraining_count = 0
    previous_status = "stable"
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

            if status == "warning" and not warning_active:

                warnings.append({
                    "Instance": engine.instance_count,
                    "Type": "Warning Episode"
                })

                warning_active = True

            if status == "stable":
                warning_active = False

            if status == "confirmed_drift":

                events.append({
                    "Instance": engine.instance_count,
                    "Phase": phase["name"],
                    "Event": "confirmed_drift"
                })

            adaptation = result.get("adaptation")

            if adaptation is not None and adaptation.get("adapted"):

                retraining_count += 1

                events.append({
                    "Instance": engine.instance_count,
                    "Phase": phase["name"],
                    "Event": "Model retrained"
                })

            rows.append({
                "Instance": engine.instance_count,
                "Phase": phase["name"],
                "Amount": features[0],
                "Transaction Type": features[1],
                "Actual Label": actual,
                "Prediction": prediction,
                "Error": error,
                "Hybrid Status": status
            })

            previous_status = status

            if processed % 10 == 0 or processed == total:

                progress.progress(processed / total)

                status_box.info(
                    f"Phase: {phase['name']} | "
                    f"Processed: {processed}/{total}"
                )

            if delay > 0:
                time.sleep(delay)

    progress.empty()
    status_box.success("Synthetic simulation completed.")

    return {
        "source": "Synthetic",
        "rows": rows,
        "events": events,
        "warnings": warnings,
        "report": build_report(
            rows,
            events,
            warnings,
            retraining_count
        )
    }


# --------------------------------------------------
# CSV ANALYSIS
# --------------------------------------------------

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

    retraining_count = 0
    warning_active = False

    progress = st.progress(0)
    status_box = st.empty()

    total = len(stream_df)

    for index, row in stream_df.iterrows():

        features = [
            float(row["amount"]),
            int(row["transaction_type"])
        ]

        actual = int(row["is_fraud"])

        result = engine.process_record(features, actual)

        prediction = result["prediction"]
        error = result["error"]
        status = result["detection"]["hybrid"]

        if status == "warning" and not warning_active:

            warnings.append({
                "Instance": engine.instance_count,
                "Type": "Warning Episode"
            })

            warning_active = True

        if status == "stable":
            warning_active = False

        if status == "confirmed_drift":

            events.append({
                "Instance": engine.instance_count,
                "Phase": "CSV Stream",
                "Event": "confirmed_drift"
            })

        adaptation = result.get("adaptation")

        if adaptation is not None and adaptation.get("adapted"):

            retraining_count += 1

            events.append({
                "Instance": engine.instance_count,
                "Phase": "CSV Stream",
                "Event": "Model retrained"
            })

        rows.append({
            "Instance": engine.instance_count,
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

    progress.empty()
    status_box.success("CSV analysis completed.")

    return {
        "source": "CSV",
        "rows": rows,
        "events": events,
        "warnings": warnings,
        "report": build_report(
            rows,
            events,
            warnings,
            retraining_count
        )
    }


# --------------------------------------------------
# SIDEBAR CONTROL CENTER
# --------------------------------------------------

st.sidebar.title("Control Center")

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
    "Start Processing",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# PROCESS DATA
# --------------------------------------------------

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
                    st.error(
                        "Please upload a CSV file first."
                    )
                    st.stop()

                dataframe = pd.read_csv(uploaded_file)

                result = run_csv_analysis(
                    dataframe,
                    delay
                )

            st.session_state["dashboard_result"] = result

    except Exception as error:

        st.error(f"Processing failed: {error}")


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

result = st.session_state.get("dashboard_result")

if result is None:

    st.info(
        "Choose a data source from Control Center "
        "and click Start Processing."
    )

else:

    report = result["report"]
    metrics = report["metrics"]

    st.divider()

    st.header("Performance Overview")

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
        "False Alarms",
        report["false_alarms"]
    )

    col4.metric(
        "Retrainings",
        report["retraining_count"]
    )

    col5.metric(
        "Total Records",
        len(result["rows"])
    )

    st.subheader("Classification Metrics")

    col1, col2, col3, col4 = st.columns(4)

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

    st.subheader("Warning Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "True Warning Episodes",
        report["true_warning_episodes"]
    )

    col2.metric(
        "False Warning Episodes",
        report["false_warning_episodes"]
    )

    col3.metric(
        "Total Warning Episodes",
        report["total_warning_episodes"]
    )

    st.subheader("Drift and Adaptation Events")

    if result["events"]:

        st.dataframe(
            pd.DataFrame(result["events"]),
            use_container_width=True
        )

    else:

        st.info("No confirmed drift or adaptation events.")

    st.subheader("Transaction Processing Results")

    results_df = pd.DataFrame(result["rows"])

    st.dataframe(
        results_df.head(100),
        use_container_width=True
    )

    st.download_button(
        "Download Results CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="DA_HDD_results.csv",
        mime="text/csv"
    )
