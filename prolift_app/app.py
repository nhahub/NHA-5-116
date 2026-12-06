import streamlit as st
import pandas as pd
import plotly.express as px

from prediction import (
    predict_engine_health,
    DATASETS,
    COLUMNS,
    DATA_DIR
)


# Page configuration
st.set_page_config(
    page_title="Prolift AI",
    page_icon="⚙️",
    layout="wide"
)


# Dashboard title
st.title("⚙️ PROLIFT AI")
st.subheader("Intelligent Predictive Maintenance System")

st.markdown(
    "Predict engine Remaining Useful Life (RUL) "
    "and monitor engine health using Machine Learning."
)

st.divider()


# Sidebar
st.sidebar.title("Configuration")

dataset_id = st.sidebar.selectbox(
    "Select Dataset",
    DATASETS
)

data_source = st.sidebar.radio(
    "Data Source",
    ["Local Sample Data", "Upload CSV File"]
)

uploaded_file = None

if data_source == "Upload CSV File":

    uploaded_file = st.sidebar.file_uploader(
        "Upload Engine Data",
        type=["csv"]
    )

st.sidebar.markdown("---")

run_prediction = st.sidebar.button(
    "Run Prediction",
    type="primary",
    use_container_width=True
)


# Prediction
if run_prediction:

    try:

        with st.spinner("Analyzing engine data..."):

            if data_source == "Local Sample Data":

                data = pd.read_csv(DATA_DIR / f"test_{dataset_id}.csv", header=None)

                data.columns = COLUMNS

            else:

                if uploaded_file is None:
                    st.warning("Please upload a CSV file.")
                    st.stop()

                data = pd.read_csv(uploaded_file)

                if not set(COLUMNS).issubset(data.columns):

                    uploaded_file.seek(0)

                    data = pd.read_csv(
                        uploaded_file,
                        header=None
                    )

                    if data.shape[1] != len(COLUMNS):
                        raise ValueError(
                            "CSV must contain the 26 C-MAPSS columns."
                        )

                    data.columns = COLUMNS

            # Validate input
            data[COLUMNS] = data[COLUMNS].apply(
                pd.to_numeric,
                errors="raise"
            )

            if data.empty:
                raise ValueError("CSV file is empty.")

            if data[["unit_id", "cycle"]].isnull().any().any():
                raise ValueError("Missing engine ID or cycle.")

            # Select latest cycle for each engine
            latest_data = (
                data.sort_values(["unit_id", "cycle"])
                .groupby("unit_id")
                .tail(1)
                .sort_values("unit_id")
            )

            # Run prediction
            results = predict_engine_health(
                dataset_id,
                latest_data
            )

            st.session_state["results"] = results
            st.session_state["dataset"] = dataset_id

    except Exception as e:

        st.session_state.pop("results", None)

        st.error(f"Prediction failed: {e}")


# Dashboard results
if "results" in st.session_state:

    results = st.session_state["results"]

    st.success(
        f"Prediction completed successfully — "
        f"{st.session_state['dataset']}"
    )

    total = len(results)

    healthy = (
        results["Health_Status"] == "Healthy"
    ).sum()

    warning = (
        results["Health_Status"] == "Warning"
    ).sum()

    critical = (
        results["Health_Status"] == "Critical"
    ).sum()

    # KPI cards
    st.header("Engine Health Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Engines", total)
    col2.metric("Healthy", healthy)
    col3.metric("Warning", warning)
    col4.metric("Critical", critical)

    col5, col6 = st.columns(2)

    col5.metric(
        "Average Predicted RUL",
        f"{results['Predicted_RUL'].mean():.2f} Cycles"
    )

    col6.metric(
        "Average Model Confidence",
        f"{results['Confidence'].mean():.2f}%"
    )

    st.divider()

    # Charts
    st.header("Engine Analytics")

    chart1, chart2 = st.columns(2)

    health_counts = pd.DataFrame({
        "Status": ["Healthy", "Warning", "Critical"],
        "Count": [healthy, warning, critical]
    })

    colors = {
        "Healthy": "#22c55e",
        "Warning": "#f59e0b",
        "Critical": "#ef4444"
    }

    with chart1:

        fig = px.pie(
            health_counts,
            names="Status",
            values="Count",
            hole=0.5,
            title="Engine Health Distribution",
            color="Status",
            color_discrete_map=colors
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with chart2:

        fig = px.histogram(
            results,
            x="Predicted_RUL",
            nbins=25,
            title="Predicted RUL Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # RUL by engine
    fig = px.bar(
        results,
        x="Engine_ID",
        y="Predicted_RUL",
        color="Health_Status",
        color_discrete_map=colors,
        title="Remaining Useful Life by Engine"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Critical engine alerts
    st.header("Maintenance Alerts")

    critical_engines = results[
        results["Health_Status"] == "Critical"
    ]

    if not critical_engines.empty:

        st.error(
            f"{len(critical_engines)} engines classified "
            "as Critical. Maintenance inspection recommended."
        )

        st.dataframe(
            critical_engines,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success("No engines classified as Critical.")

    st.divider()

    # Prediction table
    st.header("Engine Prediction Results")

    selected_status = st.selectbox(
        "Filter by Health Status",
        ["All", "Healthy", "Warning", "Critical"]
    )

    filtered_results = results

    if selected_status != "All":

        filtered_results = results[
            results["Health_Status"] == selected_status
        ]

    st.dataframe(
        filtered_results,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Predicted_RUL": st.column_config.NumberColumn(
                "Predicted RUL",
                format="%.2f"
            ),
            "Confidence": st.column_config.NumberColumn(
                "Confidence (%)",
                format="%.2f"
            )
        }
    )

    # Download results
    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Prediction Results",
        data=csv,
        file_name=(
            f"prolift_{st.session_state['dataset']}_predictions.csv"
        ),
        mime="text/csv"
    )

    st.caption(
        "RUL and health status are generated by separate models. "
        "Confidence represents the classifier's estimated probability, "
        "not guaranteed prediction accuracy. "
        "This system is a predictive maintenance prototype."
    )

else:

    st.info(
        "Select a dataset and click Run Prediction "
        "to start analyzing engine health."
    )


# Footer
st.divider()

st.caption(
    "PROLIFT AI | DEPI Machine Learning Project | Local edition | Originally deployed on AWS"
)