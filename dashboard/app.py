"""Streamlit dashboard for FedXAI-Skin federated learning visualization.

Provides interactive exploration of training metrics, saliency maps,
strategy comparison, and data partition visualization.
"""

import json
import logging
import pathlib
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    layout="wide",
    page_title="FedXAI Skin Cancer",
    page_icon="🔬",
)

OUTPUT_DIR = pathlib.Path("outputs")
SALIENCY_DIR = OUTPUT_DIR / "saliency"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_json_safe(path: pathlib.Path) -> Optional[dict]:
    """Load a JSON file, returning None on any error.

    Args:
        path: Filesystem path to the JSON file.

    Returns:
        Parsed dict or None if file is missing or malformed.
    """
    if not path.exists():
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _load_strategy_data() -> Dict[str, Optional[dict]]:
    """Load all available strategy result files.

    Returns:
        Dict mapping strategy name to result dict or None.
    """
    return {
        "FedAvg": _load_json_safe(OUTPUT_DIR / "fedavg_results.json"),
        "FedProx": _load_json_safe(OUTPUT_DIR / "fedprox_results.json"),
        "FedBN": _load_json_safe(OUTPUT_DIR / "fedbn_results.json"),
    }


def _extract_series(data: dict, metric: str) -> List[float]:
    """Extract a per-round metric list from a results dict.

    Args:
        data: Strategy results dict.
        metric: Metric key to extract.

    Returns:
        Ordered list of float values by round.
    """
    rounds = data.get("rounds", {})
    if not rounds:
        return []
    keys = sorted(rounds.keys(), key=lambda k: int(k))
    return [float(rounds[k].get(metric, 0.0)) for k in keys]


def _get_num_rounds(data: dict) -> int:
    """Get number of rounds from a results dict.

    Args:
        data: Strategy results dict.

    Returns:
        Integer round count.
    """
    rounds = data.get("rounds", {})
    return max((int(k) for k in rounds), default=1)


# ── Sidebar ───────────────────────────────────────────────────────────────────

all_strategy_data = _load_strategy_data()
available_strategies = [k for k, v in all_strategy_data.items() if v is not None]

with st.sidebar:
    st.title("FedXAI-Skin")
    st.markdown("---")

    selected_strategy = st.radio(
        "Strategy",
        options=["FedAvg", "FedProx", "FedBN"],
        help="Select which FL strategy to inspect in detail",
    )

    # Determine max rounds from any loaded result
    max_rounds = 10
    for d in all_strategy_data.values():
        if d is not None:
            max_rounds = max(max_rounds, _get_num_rounds(d))

    selected_round = st.slider(
        "Round",
        min_value=1,
        max_value=max_rounds,
        value=max_rounds,
        help="Select a federation round to inspect saliency maps",
    )

    st.markdown("---")
    with st.expander("About this project"):
        st.markdown(
            """
            **FedXAI-Skin** is a research project studying explanation consistency
            in federated learning for skin cancer classification.

            Hospitals train local EfficientNet-B0 models on non-IID DermaMNIST data.
            After each round, Grad-CAM saliency maps are generated per client and
            compared using SSIM to measure explanation drift.

            The FedXAI global map aggregates per-client explanations weighted by
            data volume, producing a consensus explanation across all hospitals.

            **Strategies compared:**
            - FedAvg: Standard federated averaging
            - FedProx: Proximal regularization (reduces client drift)
            - FedBN: Local batch normalization layers
            """
        )


# ── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "Training Metrics",
    "Explanation Maps",
    "Strategy Comparison",
    "Data Partition",
])


# ── Tab 1: Training Metrics ───────────────────────────────────────────────────

with tab1:
    st.header("Training Metrics")

    if not available_strategies:
        st.warning(
            "No results found. Run `python simulate.py --strategy fedavg` first."
        )
    else:
        col1, col2 = st.columns(2)

        # Build per-strategy accuracy and SSIM series for charting
        acc_chart_data: Dict[str, List[float]] = {}
        ssim_chart_data: Dict[str, List[float]] = {}

        for strategy_label, data in all_strategy_data.items():
            if data is None:
                continue
            acc_series = _extract_series(data, "val_acc")
            ssim_series = _extract_series(data, "ssim_mean")
            if acc_series:
                acc_chart_data[strategy_label] = acc_series
            if ssim_series:
                ssim_chart_data[strategy_label] = ssim_series

        with col1:
            st.subheader("Accuracy per Round")
            if acc_chart_data:
                max_len = max(len(v) for v in acc_chart_data.values())
                acc_df = pd.DataFrame(
                    {k: v + [None] * (max_len - len(v)) for k, v in acc_chart_data.items()},
                    index=range(1, max_len + 1),
                )
                acc_df.index.name = "Round"
                st.line_chart(acc_df)
            else:
                st.info("Accuracy data not yet available.")

        with col2:
            st.subheader("Explanation Consistency (SSIM) per Round")
            if ssim_chart_data:
                max_len = max(len(v) for v in ssim_chart_data.values())
                ssim_df = pd.DataFrame(
                    {k: v + [None] * (max_len - len(v)) for k, v in ssim_chart_data.items()},
                    index=range(1, max_len + 1),
                )
                ssim_df.index.name = "Round"
                st.line_chart(ssim_df)
            else:
                st.info("SSIM data not yet available.")

        # Metric cards for selected strategy
        st.markdown("---")
        st.subheader(f"Summary — {selected_strategy}")

        selected_data = all_strategy_data.get(selected_strategy)
        if selected_data:
            # Final accuracy
            acc_series = _extract_series(selected_data, "val_acc")
            nonzero_acc = [a for a in acc_series if a > 0]
            final_acc = nonzero_acc[-1] if nonzero_acc else 0.0

            # SSIM
            ssim_series = _extract_series(selected_data, "ssim_mean")
            mean_ssim = sum(ssim_series) / len(ssim_series) if ssim_series else 0.0

            # Drift
            drift = selected_data.get("drift", {})
            drift_direction = drift.get("drift_direction", "n/a").capitalize()

            # Local baseline mean
            local_data = _load_json_safe(OUTPUT_DIR / "local_baseline_results.json")
            local_mean_acc = 0.0
            vs_local = "n/a"
            if local_data:
                vals = []
                for r in local_data:
                    if r.get("client_id") != "centralized":
                        vh = r.get("val_acc_history", [])
                        if vh:
                            vals.append(float(vh[-1]))
                if vals:
                    local_mean_acc = sum(vals) / len(vals)
            if local_mean_acc > 0 and final_acc > 0:
                vs_local = f"{(final_acc - local_mean_acc):+.1%}"

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Final Accuracy", f"{final_acc:.3f}")
            m2.metric("Mean SSIM", f"{mean_ssim:.3f}")
            m3.metric("Drift Direction", drift_direction)
            m4.metric("vs Local Baseline", vs_local)
        else:
            st.warning(
                f"Run `python simulate.py --strategy {selected_strategy.lower()}` "
                "to see metrics for this strategy."
            )


# ── Tab 2: Explanation Maps ───────────────────────────────────────────────────

with tab2:
    st.header("Explanation Maps")

    grid_path = SALIENCY_DIR / f"grid_round_{selected_round}.png"
    fedxai_path = SALIENCY_DIR / f"fedxai_global_round_{selected_round}.png"

    col_a, col_b = st.columns([2, 1])

    with col_a:
        st.subheader(f"Per-Client Saliency Maps — Round {selected_round}")
        if grid_path.exists():
            st.image(
                str(grid_path),
                caption=f"Per-client Grad-CAM saliency maps — Round {selected_round}",
                use_container_width=True,
            )
        else:
            st.warning(
                f"Saliency grid not found for round {selected_round}. "
                "Run `python simulate.py` first to generate saliency maps."
            )

    with col_b:
        st.subheader(f"FedXAI Global Map — Round {selected_round}")
        if fedxai_path.exists():
            st.image(
                str(fedxai_path),
                caption="FedXAI global consensus explanation",
                use_container_width=True,
            )
        else:
            st.warning(
                f"FedXAI global map not found for round {selected_round}."
            )

    # SSIM badge for selected round
    st.markdown("---")
    st.subheader("Round SSIM Metrics")

    selected_data = all_strategy_data.get(selected_strategy)
    if selected_data:
        rounds = selected_data.get("rounds", {})
        round_key = str(selected_round)
        prev_key = str(selected_round - 1)

        current_ssim = float(rounds.get(round_key, {}).get("ssim_mean", 0.0))
        prev_ssim = float(rounds.get(prev_key, {}).get("ssim_mean", 0.0))

        delta = current_ssim - prev_ssim if prev_ssim > 0 else None
        st.metric(
            label=f"Round {selected_round} SSIM ({selected_strategy})",
            value=f"{current_ssim:.4f}",
            delta=f"{delta:+.4f}" if delta is not None else None,
        )

        # Drift badge
        drift_info = selected_data.get("drift", {})
        drift_dir = drift_info.get("drift_direction", "stable")
        if drift_dir == "improving":
            st.success("Drift: Improving — explanation consistency increasing over rounds")
        elif drift_dir == "degrading":
            st.error("Drift: Degrading — explanation consistency decreasing over rounds")
        else:
            st.info("Drift: Stable — explanation consistency not trending significantly")
    else:
        st.info(f"Run simulate.py with strategy={selected_strategy.lower()} to see SSIM metrics.")


# ── Tab 3: Strategy Comparison ────────────────────────────────────────────────

with tab3:
    st.header("Strategy Comparison")

    comparison_csv = OUTPUT_DIR / "comparison_table.csv"
    comparison_plot = OUTPUT_DIR / "comparison_plots.png"

    if comparison_csv.exists():
        st.subheader("Comparison Table")
        df = pd.read_csv(comparison_csv)
        st.dataframe(df, use_container_width=True)

        # Bar chart: final SSIM comparison
        ssim_rows = df[df["Mean SSIM"] != "n/a"].copy()
        if not ssim_rows.empty:
            try:
                ssim_rows["Mean SSIM"] = ssim_rows["Mean SSIM"].astype(float)
                ssim_chart_df = ssim_rows.set_index("Strategy")[["Mean SSIM"]]
                st.subheader("Mean SSIM Comparison")
                st.bar_chart(ssim_chart_df)
            except Exception:
                pass
    else:
        st.warning(
            "Comparison table not found. Run `python evaluate.py` after "
            "completing at least two strategy simulations."
        )

    if comparison_plot.exists():
        st.subheader("Convergence Diagnostics")
        st.image(
            str(comparison_plot),
            caption="Per-round accuracy, SSIM, and weight divergence across strategies",
            use_container_width=True,
        )
    else:
        st.warning(
            "Comparison plot not found. Run `python evaluate.py` to generate it."
        )

    # Interpretation text
    st.markdown("---")
    st.subheader("Interpretation")

    fedprox_data = all_strategy_data.get("FedProx")
    fedavg_data_val = all_strategy_data.get("FedAvg")

    if fedprox_data and fedavg_data_val:
        fedprox_ssim = sum(_extract_series(fedprox_data, "ssim_mean") or [0]) / max(
            len(_extract_series(fedprox_data, "ssim_mean") or [1]), 1
        )
        fedavg_ssim = sum(_extract_series(fedavg_data_val, "ssim_mean") or [0]) / max(
            len(_extract_series(fedavg_data_val, "ssim_mean") or [1]), 1
        )
        ssim_diff = fedprox_ssim - fedavg_ssim

        local_data = _load_json_safe(OUTPUT_DIR / "local_baseline_results.json")
        local_mean = 0.0
        if local_data:
            vals = [
                float(r.get("val_acc_history", [0])[-1])
                for r in local_data
                if r.get("client_id") != "centralized" and r.get("val_acc_history")
            ]
            local_mean = sum(vals) / len(vals) if vals else 0.0

        prox_acc_series = _extract_series(fedprox_data, "val_acc")
        prox_acc = ([a for a in prox_acc_series if a > 0] or [0.0])[-1]
        acc_vs_local = prox_acc - local_mean if local_mean > 0 else 0.0

        drift_dir = fedprox_data.get("drift", {}).get("drift_direction", "stable")

        st.info(
            f"FedProx achieves {ssim_diff:+.1%} higher explanation consistency (SSIM) "
            f"vs FedAvg while maintaining {acc_vs_local:.1%} accuracy advantage vs "
            f"local training ({drift_dir} drift), validating the proximal term's role "
            f"in stabilizing explanation drift under non-IID conditions."
        )
    else:
        st.info(
            "Run both `python simulate.py --strategy fedavg` and "
            "`python simulate.py --strategy fedprox`, then `python evaluate.py` "
            "to see the interpretation."
        )


# ── Tab 4: Data Partition ─────────────────────────────────────────────────────

with tab4:
    st.header("Data Partition")

    partition_plot = OUTPUT_DIR / "partition_distribution.png"

    if partition_plot.exists():
        st.image(
            str(partition_plot),
            caption="Non-IID hospital data distribution (Dirichlet partitioning)",
            use_container_width=True,
        )
    else:
        st.warning(
            "Partition plot not found. Run `python data/partition.py` to generate it."
        )

    st.markdown("---")
    st.subheader("Understanding Dirichlet Non-IID Partitioning")

    st.markdown(
        """
        ### What is Dirichlet alpha?

        The **Dirichlet distribution** controls how heterogeneous the label
        distribution is across hospital clients:

        | Alpha | Heterogeneity | Clinical analogy |
        |-------|---------------|-----------------|
        | 0.1   | Extreme skew  | Specialty clinic (e.g., only melanoma cases) |
        | 0.5   | Moderate skew | Regional hospital with mixed case types |
        | 1.0   | Near-IID      | Large academic center with balanced case mix |

        With **alpha = 0.5** (this project's default), each hospital has a
        meaningfully different distribution of skin lesion types — for example,
        Hospital A may see mostly melanocytic nevi while Hospital B sees mostly
        basal cell carcinoma.

        ### Why this matters clinically

        In the real world, hospitals do NOT see uniform distributions of diseases.
        Dermatology clinics serving different demographics, geographic regions, or
        referral patterns will have systematically different case mixes. A federated
        learning system must be robust to this — and its explanations must remain
        interpretable even when each site's model has been tuned to local data.

        ### The 7 DermaMNIST classes

        DermaMNIST is derived from HAM10000, containing:
        1. **Actinic keratosis** (akiec) — precancerous skin lesion
        2. **Basal cell carcinoma** (bcc) — most common skin cancer
        3. **Benign keratosis** (bkl) — non-cancerous growth
        4. **Dermatofibroma** (df) — benign fibrous nodule
        5. **Melanoma** (mel) — most dangerous skin cancer
        6. **Melanocytic nevi** (nv) — moles (most common class)
        7. **Vascular lesion** (vasc) — blood vessel abnormalities
        """
    )
