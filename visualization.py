
import streamlit as st
import pandas as pd
import plotly.express as px
import ollama


# ==========================================
# AI VISUALIZATION INSIGHTS
# ==========================================

def generate_visualization_insights(df, model):

    numeric = df.select_dtypes(
        include="number"
    )

    summary = f"""
Dataset rows: {len(df)}
Dataset columns: {len(df.columns)}

Column information:
{df.dtypes.to_string()}

Missing values:
{df.isnull().sum().to_string()}

Numeric summary:
{numeric.describe().to_string() if not numeric.empty else "No numeric columns"}

Categorical summary:
{df.describe(include=["object", "category"]).to_string()
 if not df.select_dtypes(include=["object", "category"]).empty
 else "No categorical columns"}
"""

    prompt = f"""
You are a professional data analyst.

Analyse this dataset summary:

{summary}

Provide:

1. Important observations.
2. Interesting patterns.
3. Possible relationships between variables.
4. Recommended visualizations.
5. Potential data quality concerns.
6. Business insights.

Rules:
- Use only information supported by the summary.
- Do not invent statistics.
- Distinguish observations from hypotheses.
- Explain findings in simple language.
- Recommend charts using actual column names.
"""

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# ==========================================
# VISUALIZATION STUDIO
# ==========================================

def render_visualization(df, model):

    st.divider()

    st.header("📊 AI Data Visualization Studio")

    st.write(
        "Create interactive charts from your dataset "
        "and use local AI to understand your data."
    )

    numeric_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_cols = [
        col for col in df.columns
        if col not in numeric_cols
    ]

    chart_types = [
        "Bar Chart",
        "Line Chart",
        "Scatter Plot",
        "Histogram",
        "Box Plot",
        "Pie Chart",
        "Correlation Heatmap"
    ]

    # ======================================
    # CHART CONTROLS
    # ======================================

    st.subheader("🎨 Chart Builder")

    chart_type = st.selectbox(
        "Select visualization type",
        chart_types,
        key="visual_chart_type"
    )

    if chart_type == "Correlation Heatmap":

        if len(numeric_cols) < 2:

            st.warning(
                "At least two numeric columns are needed "
                "for a correlation heatmap."
            )

            return

        selected_numeric = st.multiselect(
            "Select numeric columns",
            numeric_cols,
            default=numeric_cols,
            key="visual_heatmap_cols"
        )

        if len(selected_numeric) < 2:

            st.warning("Select at least two numeric columns.")
            return

        corr = df[selected_numeric].corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            title="Variable Correlation Heatmap",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1
        )

    else:

        if chart_type in [
            "Histogram", "Scatter Plot"
        ]:

            x_options = numeric_cols

        elif chart_type == "Pie Chart":

            x_options = categorical_cols

        else:

            x_options = df.columns.tolist()

        if not x_options:

            st.warning(
                "Your dataset does not have suitable columns "
                "for this chart."
            )

            return

        x_col = st.selectbox(
            "Select X-axis / Category",
            x_options,
            key="visual_x_column"
        )

        y_options = ["(Count)"] + numeric_cols

        if chart_type in [
            "Line Chart",
            "Scatter Plot",
            "Box Plot"
        ]:

            if not numeric_cols:

                st.warning(
                    "This chart requires numeric columns."
                )

                return

            y_options = numeric_cols

        y_col = st.selectbox(
            "Select Y-axis / Measure",
            y_options,
            key="visual_y_column"
        )

        color_options = ["None"] + categorical_cols

        color_col = st.selectbox(
            "Group / Colour By",
            color_options,
            key="visual_color_column"
        )

        color_arg = (
            None if color_col == "None"
            else color_col
        )

        # ==================================
        # BAR CHART
        # ==================================

        if chart_type == "Bar Chart":

            if y_col == "(Count)":

                chart_data = (
                    df[x_col]
                    .fillna("(Missing)")
                    .astype(str)
                    .value_counts()
                    .head(30)
                    .rename_axis(x_col)
                    .reset_index(name="Count")
                )

                fig = px.bar(
                    chart_data,
                    x=x_col,
                    y="Count",
                    title=f"Count by {x_col}"
                )

            else:

                fig = px.bar(
                    df,
                    x=x_col,
                    y=y_col,
                    color=color_arg,
                    title=f"{y_col} by {x_col}"
                )

        # ==================================
        # LINE CHART
        # ==================================

        elif chart_type == "Line Chart":

            fig = px.line(
                df.sort_values(x_col),
                x=x_col,
                y=y_col,
                color=color_arg,
                markers=True,
                title=f"{y_col} Trend by {x_col}"
            )

        # ==================================
        # SCATTER PLOT
        # ==================================

        elif chart_type == "Scatter Plot":

            fig = px.scatter(
                df,
                x=x_col,
                y=y_col,
                color=color_arg,
                hover_data=df.columns.tolist(),
                title=f"{x_col} vs {y_col}"
            )

        # ==================================
        # HISTOGRAM
        # ==================================

        elif chart_type == "Histogram":

            fig = px.histogram(
                df,
                x=x_col,
                color=color_arg,
                title=f"Distribution of {x_col}",
                marginal="box"
            )

        # ==================================
        # BOX PLOT
        # ==================================

        elif chart_type == "Box Plot":

            fig = px.box(
                df,
                x=x_col if x_col != y_col else None,
                y=y_col,
                color=color_arg,
                title=f"Distribution of {y_col}"
            )

        # ==================================
        # PIE CHART
        # ==================================

        elif chart_type == "Pie Chart":

            if y_col == "(Count)":

                chart_data = (
                    df[x_col]
                    .fillna("(Missing)")
                    .astype(str)
                    .value_counts()
                    .head(20)
                    .rename_axis(x_col)
                    .reset_index(name="Count")
                )

                fig = px.pie(
                    chart_data,
                    names=x_col,
                    values="Count",
                    title=f"Distribution of {x_col}"
                )

            else:

                fig = px.pie(
                    df,
                    names=x_col,
                    values=y_col,
                    title=f"{y_col} by {x_col}"
                )

    # ======================================
    # DISPLAY CHART
    # ======================================

    st.subheader("📈 Visualization Preview")

    fig.update_layout(
        template="plotly_dark",
        height=550
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    # ======================================
    # EXPORT CHART
    # ======================================

    html_chart = fig.to_html(
        full_html=True,
        include_plotlyjs=True
    )

    st.download_button(
        "📥 Download Interactive Chart",
        data=html_chart,
        file_name="data_visualization.html",
        mime="text/html"
    )

    # ======================================
    # AI INSIGHTS
    # ======================================

    st.divider()

    st.subheader("🧠 AI Visualization Insights")

    st.write(
        "Ask Qwen to analyse your dataset and "
        "recommend useful visualizations."
    )

    if st.button(
        "✨ Generate AI Data Insights",
        width="stretch"
    ):

        with st.spinner(
            "Qwen is analysing your dataset..."
        ):

            try:

                insights = generate_visualization_insights(
                    df,
                    model
                )

                st.session_state.visualization_insights = insights

            except Exception as e:

                st.error(
                    f"AI analysis failed: {e}"
                )

    if st.session_state.get("visualization_insights"):

        st.markdown(
            st.session_state.visualization_insights
        )
