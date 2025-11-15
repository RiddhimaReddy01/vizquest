# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="Banking Access & Consumer Complaints",
    layout="wide",
)

# ---------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------
ACCESS_ORDER = ["Low-access", "Mid-access", "High-access"]

ACCESS_COLORS = {
    "Low-access": "#d62728",   # red
    "Mid-access": "#ff7f0e",   # orange
    "High-access": "#2ca02c",  # green
}

MAP_LABELS = {
    "complaint_pressure_index": "Consumer Pain Index (0–1)",
    "complaints_per_100k": "Complaints per 100k adults",
    "complaints_per_branch": "Complaints per branch",
    "branches_per_100k": "Branches per 100k adults",
}

ELASTICITY = -0.5  # -0.5% complaints for +1% branches in low-access states


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------
@st.cache_data
def load_state_summary(
    df_states: pd.DataFrame = None,
    path: str = r"C:\Users\riddh\OneDrive\Desktop\capital_one\state_summary.csv"
) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Ensure numeric types
    num_cols = [
        "population_18_plus",
        "branches",
        "complaints",
        "complaints_per_100k",
        "complaints_per_branch",
        "overdraft_complaints",
        "servicing_complaints",
        "timely_yes",
        "timely_no",
        "disputed_yes",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # --- Derived metrics from state_summary ---

    # Shares of complaint types
    df["total_complaints"] = df["complaints"]
    df["overdraft_share"] = df["overdraft_complaints"] / df["total_complaints"]
    df["servicing_share"] = df["servicing_complaints"] / df["total_complaints"]

    # Service quality
    df["timely_response_rate"] = df["timely_yes"] / (
        df["timely_yes"] + df["timely_no"]
    )
    df["dispute_rate"] = df["disputed_yes"] / df["total_complaints"]

    # Branch access per 100k adults
    df["branches_per_100k"] = (
        df["branches"] / df["population_18_plus"] * 100_000
    )

    # Access groups based on branch density quantiles
    q1 = df["branches_per_100k"].quantile(0.33)
    q2 = df["branches_per_100k"].quantile(0.66)

    def _access_group(x):
        if x <= q1:
            return "Low-access"
        elif x <= q2:
            return "Mid-access"
        else:
            return "High-access"

    df["access_group"] = df["branches_per_100k"].apply(_access_group)

    # Complaint pressure index (normalized composite)
    def _norm(col):
        return (col - col.min()) / (col.max() - col.min())

    df["complaint_pressure_index"] = (
        0.4 * _norm(df["complaints_per_100k"])
        + 0.4 * _norm(df["complaints_per_branch"])
        + 0.2 * _norm(1 - df["timely_response_rate"])
    )

    return df


@st.cache_data
def load_complaints(
    df_states: pd.DataFrame,
    path: str = r"C:\Users\riddh\OneDrive\Desktop\complaints_data.csv"
) -> pd.DataFrame:
    """
    Load the complaints dataset, standardize state codes, and attach access_group
    from the state summary dataframe. Matches your actual CFPB-like columns.
    """

    # 1) Load raw CSV
    complaints = pd.read_csv(path)

    # 2) Rename columns from CFPB style → snake_case used in the app
    complaints = complaints.rename(columns={
        "Date received": "date_received",
        "Date sent to company": "date_sent_to_company",
        "State": "state",
        "ZIP code": "zip_code",
        "Submitted via": "submitted_via",
        "Issue": "issue",
        "Sub-issue": "sub_issue",
        "Product": "product",
        "Sub-product": "sub_product",
        "Consumer complaint narrative": "complaint_narrative",
        "Company public response": "company_public_response",
        "Company": "company",
        "Tags": "tags",
        "Consumer consent provided?": "consumer_consent",
        "Company response to consumer": "company_response",
        "Timely response?": "timely_response",
        "Consumer disputed?": "consumer_disputed",
        "Complaint ID": "complaint_id",
    })

    # 3) Convert dates if present
    for col in ["date_received", "date_sent_to_company"]:
        if col in complaints.columns:
            complaints[col] = pd.to_datetime(complaints[col], errors="coerce")

    # 4) Standardize state code
    if "state" not in complaints.columns:
        raise KeyError("Column 'State' / 'state' not found in complaints_data.csv")
    complaints["state"] = complaints["state"].astype(str).str.upper()

    # 5) Attach access_group from df_states
    if df_states is None:
        raise ValueError("df_states is None. Pass the state summary dataframe into load_complaints().")
    if "state" not in df_states.columns or "access_group" not in df_states.columns:
        raise KeyError("df_states must contain 'state' and 'access_group' columns.")

    access_map = df_states[["state", "access_group"]].drop_duplicates()
    complaints = complaints.merge(access_map, on="state", how="left")

    # 6) Timely / disputed flags (now using renamed columns)
    complaints["timely_response_flag"] = complaints.get("timely_response", pd.Series(index=complaints.index)).eq("Yes")
    complaints["disputed_flag"] = complaints.get("consumer_disputed", pd.Series(index=complaints.index)).eq("Yes")

    return complaints


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
df = load_state_summary()
complaints = load_complaints(df)

df["access_group"] = pd.Categorical(df["access_group"], ACCESS_ORDER)
df = df.sort_values("access_group")


# ---------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------
st.sidebar.header("Controls")

map_metric = st.sidebar.selectbox(
    "Map focus",
    options=list(MAP_LABELS.keys()),
    format_func=lambda x: MAP_LABELS[x],
)

scatter_view = st.sidebar.radio(
    "Relationship view",
    options=[
        "Access vs Complaints per 100k",
        "Access vs Consumer Pain Index",
        "Complaints per branch vs Dispute rate",
    ],
)

# Map scatter_view → x,y cols
if scatter_view == "Access vs Complaints per 100k":
    scatter_x = "branches_per_100k"
    scatter_y = "complaints_per_100k"
elif scatter_view == "Access vs Consumer Pain Index":
    scatter_x = "branches_per_100k"
    scatter_y = "complaint_pressure_index"
else:
    scatter_x = "complaints_per_branch"
    scatter_y = "dispute_rate"

focus_state = st.sidebar.selectbox(
    "Optional focus state",
    options=["All states"] + sorted(df["state_full"].unique()),
)


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.title("Banking Access & Consumer Complaints Across U.S. States")

st.markdown(
    """
**Executive Summary**

- **Consumer pain is concentrated in low-access states**, where complaints per 100k adults are significantly higher despite similar service SLAs.
- Across all access groups, **servicing issues (not fees)** dominate complaints, indicating day-to-day operational friction rather than pricing as the main driver.
- A targeted increase in **branch (or equivalent digital) access in low-access states** can materially reduce complaint intensity in the highest-pressure markets.
"""
)

tab_overview, tab_root, tab_solution = st.tabs(
    ["Overview", "Root Cause", "Solution & Impact"]
)

# ---------------------------------------------------------
# TAB 1: OVERVIEW
# ---------------------------------------------------------
with tab_overview:
    st.subheader("Overview: Where Is Consumer Pain Highest?")

    st.markdown(
        """
**Key Insight:**  
Low-access states show **elevated complaints per 100k adults** and higher load per branch, even though
timely response rates are similar nationwide. This points to **structural access gaps**, not SLA failures.
"""
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Median branch access (branches per 100k adults)",
            f"{df['branches_per_100k'].median():.1f}",
        )

    with col2:
        st.metric(
            "Median complaint intensity (complaints per 100k adults)",
            f"{df['complaints_per_100k'].median():.1f}",
        )

    with col3:
        low_median = df[df["access_group"] == "Low-access"]["complaints_per_branch"].median()
        high_median = df[df["access_group"] == "High-access"]["complaints_per_branch"].median()
        st.metric(
            "Complaints per branch (low vs high access)",
            f"{low_median:.1f} vs {high_median:.1f}",
        )

    with col4:
        st.metric(
            "Median timely response rate",
            f"{df['timely_response_rate'].median() * 100:.2f}%",
        )

    st.markdown("---")

    c1, c2 = st.columns([1, 1.2])

    # Choropleth map
    with c1:
        st.markdown("#### Complaint Pressure by State")

        fig_map = px.choropleth(
            df,
            locations="state",
            locationmode="USA-states",
            color=map_metric,
            color_continuous_scale="Reds",
            scope="usa",
            hover_name="state_full",
            hover_data={
                "complaints_per_100k": ":.1f",
                "complaints_per_branch": ":.2f",
                "branches_per_100k": ":.1f",
                "complaint_pressure_index": ":.2f",
                "state": False,
            },
        )
        fig_map.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            coloraxis_colorbar_title=MAP_LABELS[map_metric],
        )
        st.plotly_chart(fig_map, use_container_width=True)

        st.caption(
            "Darker states concentrate higher consumer pain based on the selected metric."
        )

    # Scatter: access vs pain
    with c2:
        st.markdown("#### Access vs Consumer Pain")

        df_scatter = df.dropna(
            subset=[scatter_x, scatter_y, "complaints_per_100k"]
        )

        fig_scatter = px.scatter(
            df_scatter,
            x=scatter_x,
            y=scatter_y,
            text="state",
            color="access_group",
            color_discrete_map=ACCESS_COLORS,
            size="complaints_per_100k",
            trendline="ols",
            labels={
                "branches_per_100k": "Branches per 100k adults (Access)",
                "complaints_per_100k": "Complaints per 100k adults (Pain)",
                "complaints_per_branch": "Complaints per branch (Load)",
                "complaint_pressure_index": "Consumer Pain Index (0–1)",
                "dispute_rate": "Dispute rate",
            },
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_layout(legend_title_text="Access group")

        # Highlight focus state if selected
        if focus_state != "All states":
            focus_abbr = df[df["state_full"] == focus_state]["state"].iloc[0]
            fig_scatter.add_scatter(
                x=df_scatter[df_scatter["state"] == focus_abbr][scatter_x],
                y=df_scatter[df_scatter["state"] == focus_abbr][scatter_y],
                mode="markers+text",
                text=[focus_abbr],
                marker=dict(size=18, line=dict(width=2, color="black")),
                showlegend=False,
            )

        st.plotly_chart(fig_scatter, use_container_width=True)

        st.caption(
            "Top-left in these views highlights **true banking deserts** (low access, high pain). "
            "Bottom-right highlights **pure operational problems** (good access, high complaints)."
        )

    with st.expander("Data & Methodology"):
        st.markdown(
            """
- **State summary** combines population, branch counts, and complaint counts from regulatory and public sources.  
- **Consumer Pain Index** is a normalized composite of complaints per 100k, complaints per branch, and (1 – timely response rate).  
- **Access groups** are based on tertiles of branches per 100k adults (Low / Mid / High).  
- All metrics are at **state level**, using the most recent available year in the source data.
"""
        )

# ---------------------------------------------------------
# TAB 2: ROOT CAUSE
# ---------------------------------------------------------
with tab_root:
    st.subheader("Root Cause: What Kind of Problems Drive Complaints?")

    st.markdown(
        """
**Key Insight:**  
Across all access groups, **servicing issues** account for the majority of complaints, while overdraft/fee issues
are a small minority. Service SLAs (timely responses, low dispute rates) look strong, so pain is driven by
**day-to-day operational friction**, not pricing or SLA breaches.
"""
    )

    # --- Complaint mix: overdraft vs servicing, by access group ---
    mix_df = (
        df.groupby("access_group", as_index=False)[["overdraft_share", "servicing_share"]]
        .mean()
    )
    mix_long = mix_df.melt(
        id_vars="access_group",
        value_vars=["overdraft_share", "servicing_share"],
        var_name="complaint_type",
        value_name="share",
    )

    # --- Service quality summary by access_group ---
    service_df = (
        df.groupby("access_group", as_index=False)
        .agg(
            timely_response_rate=("timely_response_rate", "mean"),
            dispute_rate=("dispute_rate", "mean"),
        )
    )
    service_df["access_group"] = pd.Categorical(service_df["access_group"], ACCESS_ORDER)
    service_df = service_df.sort_values("access_group")

    # Top row: complaint mix + service quality
    r1, r2 = st.columns(2)

    with r1:
        st.markdown("##### Complaint Mix: Overdraft vs Servicing")

        fig_mix = px.bar(
            mix_long,
            x="complaint_type",
            y="share",
            color="access_group",
            color_discrete_map=ACCESS_COLORS,
            barmode="group",
            labels={
                "complaint_type": "Complaint category",
                "share": "Average share of complaints",
                "access_group": "Access group",
            },
        )
        fig_mix.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_mix, use_container_width=True)

        st.caption(
            "Servicing-related issues dominate across all access groups, supporting an **operational root cause**."
        )

    with r2:
        st.markdown("##### Service Quality by Access Group")

        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("Timely response rate")

            fig_time = px.bar(
                service_df,
                x="access_group",
                y="timely_response_rate",
                color="access_group",
                color_discrete_map=ACCESS_COLORS,
                labels={
                    "access_group": "Access group",
                    "timely_response_rate": "Timely response rate",
                },
            )
            fig_time.update_yaxes(range=[0.95, 1.0], tickformat=".0%")
            fig_time.update_layout(
                xaxis_title="",
                yaxis_title="",
                showlegend=False,
            )
            st.plotly_chart(fig_time, use_container_width=True)

        with c_right:
            st.markdown("Dispute rate")

            fig_disp = px.bar(
                service_df,
                x="access_group",
                y="dispute_rate",
                color="access_group",
                color_discrete_map=ACCESS_COLORS,
                labels={
                    "access_group": "Access group",
                    "dispute_rate": "Dispute rate",
                },
            )
            fig_disp.update_yaxes(tickformat=".1%")
            fig_disp.update_layout(
                xaxis_title="",
                yaxis_title="",
                showlegend=False,
            )
            st.plotly_chart(fig_disp, use_container_width=True)

        st.caption(
            "Timely response rates are uniformly high and disputes are rare, so SLA metrics do **not** explain "
            "where complaints are coming from."
        )

    st.markdown("---")

    # ---------------------------------------------------------
    # ADDITIONAL ROOT-CAUSE VISUALS FROM complaints_data
    # ---------------------------------------------------------
    st.markdown("#### Deeper Operational Drivers from Complaint-Level Data")

    c3, c4 = st.columns(2)

    # ---- Chart 3: Top complaint issues by access group ----
    with c3:
        st.markdown("##### Top Complaint Issues by Access Group")

        c_issues = complaints.dropna(subset=["access_group", "issue"]).copy()
        top_n = 5
        top_issues = c_issues["issue"].value_counts().head(top_n).index
        issues_top = c_issues[c_issues["issue"].isin(top_issues)]

        issue_summary = (
            issues_top.groupby(["access_group", "issue"])
            .size()
            .reset_index(name="count")
        )

        fig_issue = px.bar(
            issue_summary,
            x="count",
            y="issue",
            color="access_group",
            color_discrete_map=ACCESS_COLORS,
            barmode="group",
            orientation="h",
            labels={
                "issue": "Complaint issue",
                "count": "Number of complaints",
                "access_group": "Access group",
            },
        )
        fig_issue.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_issue, use_container_width=True)

        st.caption(
            "Shows which **specific issues** dominate complaints in low- vs high-access states. "
            "A concentration of servicing issues in low-access states points to structural operational gaps."
        )

    # ---- Chart 4: Submission channel mix by access group ----
    with c4:
        st.markdown("##### How Do Consumers Complain? (Channel Mix)")

        c_channels = complaints.dropna(subset=["access_group", "submitted_via"]).copy()

        channel_summary = (
            c_channels.groupby(["access_group", "submitted_via"])
            .size()
            .reset_index(name="count")
        )
        channel_summary["share"] = (
            channel_summary["count"]
            / channel_summary.groupby("access_group")["count"].transform("sum")
        )

        fig_channel = px.bar(
            channel_summary,
            x="submitted_via",
            y="share",
            color="access_group",
            color_discrete_map=ACCESS_COLORS,
            barmode="group",
            labels={
                "submitted_via": "Submission channel",
                "share": "Share of complaints",
                "access_group": "Access group",
            },
        )
        fig_channel.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_channel, use_container_width=True)

        st.caption(
            "Differences in channel mix (web vs phone vs mail) can signal a **digital access gap**, "
            "which may slow resolution and amplify perceived pain in low-access states."
        )

# ---------------------------------------------------------
# TAB 3: SOLUTION & IMPACT (simple simulation)
# ---------------------------------------------------------
with tab_solution:
    st.subheader("Solution & Impact: What If We Add Access Where It Hurts Most?")

    st.markdown(
        """
**Key Insight:**  
A targeted expansion of branch (or equivalent digital) access in low-access states can **meaningfully reduce**
complaints per 100k adults in the highest-pressure markets, improving both fairness and customer trust.

We simulate a simple policy: **increase branch access in low-access states** and estimate the reduction in
complaint intensity using a stylized elasticity assumption:

- For every **+10%** increase in branches per 100k adults in low-access states,  
  we assume a **–5%** change in complaints per 100k (elasticity −0.5).
"""
    )

    delta_pct = st.slider(
        "Increase branches per 100k adults in low-access states by (%)",
        min_value=0,
        max_value=100,
        value=20,
        step=5,
    )

    df_before = df.copy()
    df_after = df.copy()

    mask_low = df_after["access_group"] == "Low-access"
    scale = 1 + delta_pct / 100.0

    # Increase branch access in low-access states
    df_after.loc[mask_low, "branches_per_100k"] *= scale

    # Apply elastic reduction in complaints_per_100k for low-access states
    complaints_scale = 1 + ELASTICITY * (delta_pct / 100.0)
    df_after.loc[mask_low, "complaints_per_100k"] *= max(complaints_scale, 0)

    # Recompute pressure index after intervention
    def _norm(col):
        return (col - col.min()) / (col.max() - col.min())

    df_after["complaint_pressure_index"] = (
        0.4 * _norm(df_after["complaints_per_100k"])
        + 0.4 * _norm(df_after["complaints_per_branch"])
        + 0.2 * _norm(1 - df_after["timely_response_rate"])
    )

    st.markdown("#### Impact Summary (Low-access States Only)")

    b_low = df_before[df_before["access_group"] == "Low-access"]
    a_low = df_after[df_after["access_group"] == "Low-access"]

    cols = st.columns(4)
    with cols[0]:
        st.metric(
            "Avg branches per 100k (low-access)",
            f"{b_low['branches_per_100k'].mean():.1f}",
            f"{a_low['branches_per_100k'].mean() - b_low['branches_per_100k'].mean():+.1f}",
        )
    with cols[1]:
        st.metric(
            "Avg complaints per 100k (low-access)",
            f"{b_low['complaints_per_100k'].mean():.1f}",
            f"{a_low['complaints_per_100k'].mean() - b_low['complaints_per_100k'].mean():+.1f}",
        )
    with cols[2]:
        st.metric(
            "Avg Consumer Pain Index (low-access)",
            f"{b_low['complaint_pressure_index'].mean():.2f}",
            f"{a_low['complaint_pressure_index'].mean() - b_low['complaint_pressure_index'].mean():+.2f}",
        )
    with cols[3]:
        total_drop = b_low["complaints_per_100k"].sum() - a_low["complaints_per_100k"].sum()
        st.metric(
            "Total complaints per 100k avoided (sum across low-access states)",
            f"{total_drop:.1f}",
        )

    st.markdown("#### State-level View (Low-access States)")

    show_n = st.slider(
        "Show top N low-access states by baseline Consumer Pain Index",
        min_value=5,
        max_value=len(b_low),
        value=min(10, len(b_low)),
    )

    b_ranked = b_low.sort_values("complaint_pressure_index", ascending=False).head(show_n)
    a_ranked = a_low.set_index("state").loc[b_ranked["state"]].reset_index()

    comp_table = pd.DataFrame(
        {
            "state": b_ranked["state"],
            "state_full": b_ranked["state_full"],
            "branches_per_100k_before": b_ranked["branches_per_100k"],
            "branches_per_100k_after": a_ranked["branches_per_100k"],
            "complaints_per_100k_before": b_ranked["complaints_per_100k"],
            "complaints_per_100k_after": a_ranked["complaints_per_100k"],
            "pressure_index_before": b_ranked["complaint_pressure_index"],
            "pressure_index_after": a_ranked["complaint_pressure_index"],
        }
    )

    st.dataframe(
        comp_table.style.format(
            {
                "branches_per_100k_before": "{:.1f}",
                "branches_per_100k_after": "{:.1f}",
                "complaints_per_100k_before": "{:.1f}",
                "complaints_per_100k_after": "{:.1f}",
                "pressure_index_before": "{:.2f}",
                "pressure_index_after": "{:.2f}",
            }
        ),
        use_container_width=True,
    )

    st.caption(
        "This stylized scenario illustrates how **targeted access expansion in low-access states** can reduce "
        "complaint intensity and improve the Consumer Pain Index, especially in the highest-pressure markets."
    )
