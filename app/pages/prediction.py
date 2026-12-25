"""Risk Predictor page — 2-column split workbench with live result panel."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from adapters.ml.shap_explainer import ShapExplainer
from adapters.visualization.labels import feature_label
from adapters.visualization.plotly_charts import risk_gauge, shap_waterfall
from app.components import ui_theme
from application.use_cases import PredictSingleOrderUseCase
from domain.models import Order, OrderItem, RiskThresholds
from domain.services import (
    DEFAULT_RISK_THRESHOLD,
    classify_risk_category,
    compute_mode_delta,
    extract_features,
    predict_class,
)


def _build_order_from_form(
    shipping_mode: str,
    days: int,
    region: str,
    benefit: float,
    sales: float,
    profit: float,
    *,
    order_month: int = 6,
    order_dow: int = 2,
    item_count: int = 1,
    total_qty: int = 1,
    total_discount: float = 0.0,
) -> Order:
    """Construct a domain Order from form inputs."""
    qty_per_item = max(1, total_qty // max(1, item_count))
    avg_price = sales / max(1, total_qty)
    disc_per_item = total_discount / max(1, item_count)
    items = [
        OrderItem(
            order_item_id=i + 1,
            product_card_id=f"INPUT-{i + 1:04d}",
            quantity=(
                qty_per_item
                if i < item_count - 1
                else max(1, total_qty - qty_per_item * (item_count - 1))
            ),
            unit_price=avg_price,
            discount=disc_per_item,
            discount_rate=(total_discount / sales) if sales > 0 else 0.0,
            profit_ratio=(profit / sales) if sales > 0 else 0.0,
            sales=sales / max(1, item_count),
            item_total=(sales - total_discount) / max(1, item_count),
        )
        for i in range(max(1, item_count))
    ]
    base = datetime(2025, order_month, 1)
    day_offset = (order_dow - base.weekday()) % 7
    order_dt = datetime(2025, order_month, 1 + day_offset)

    return Order(
        order_id=0,
        order_date=order_dt,
        order_customer_id=0,
        order_region=region,
        order_country="N/A",
        order_state="N/A",
        order_status="NEW",
        order_city="N/A",
        order_zipcode="",
        shipping_mode=shipping_mode,
        days_for_shipment_scheduled=days,
        benefit_per_order=benefit,
        sales_per_customer=sales,
        order_profit_per_order=profit,
        items=items,
        late_delivery_risk=None,
    )


_EXPLANATION_BY_CAT = {
    "Critical Risk": "This score falls in the highest risk band. Review the shipment before dispatch.",
    "High Risk": "Historical patterns indicate elevated delay risk for this order profile.",
    "Medium Risk": "Risk is moderate. Monitor the shipment if operational capacity allows.",
    "Low Risk": "Historical patterns suggest a lower likelihood of late delivery.",
}


def render_prediction_tab(
    pipeline: dict[str, Any],
    *,
    threshold: float = DEFAULT_RISK_THRESHOLD,
    risk_thresholds: RiskThresholds | None = None,
) -> None:
    """Render Risk Predictor as a 2-column split workbench + full-width SHAP below."""
    ui_theme.render(
        ui_theme.header(
            eyebrow="Risk Predictor · Single Order",
            headline="Score one order before shipment",
            summary=(
                "Enter pre-shipment order details on the left to compute a late-delivery probability, "
                f"compare it against the active threshold ({threshold:.2f}), and read the SHAP breakdown."
            ),
        )
    )

    region_options = sorted({o.order_region for o in pipeline["orders"]})
    mode_rates: dict[str, float] = (
        pipeline.get("full_mode_rates") or pipeline.get("mode_rates_train") or {}
    )

    form_col, result_col = st.columns([0.92, 1.08], gap="large")

    with form_col:
        ui_theme.render(
            ui_theme.section_title("1. Shipping details", "Service tier, destination, and dispatch window.")
        )
        s1, s2 = st.columns(2, gap="small")
        with s1:
            shipping_mode = st.selectbox(
                "Shipping mode",
                options=["Standard Class", "First Class", "Second Class", "Same Day"],
                index=0,
                help=(
                    "Full-dataset late rates: First Class 95.3%, Second Class 76.7%, "
                    "Same Day 46.2%, Standard Class 38.1%."
                ),
            )
        with s2:
            region = st.selectbox(
                "Order region",
                options=region_options,
                index=(
                    region_options.index("Western Europe")
                    if "Western Europe" in region_options
                    else 0
                ),
                format_func=lambda r: " ".join(r.split()),
            )
        days = st.slider(
            "Scheduled shipment days",
            min_value=0,
            max_value=10,
            value=4,
            help="Planned days between order placement and warehouse dispatch.",
        )

        ui_theme.render(
            ui_theme.section_title("2. Financial details", "Monetary values recorded at checkout.")
        )
        f1, f2 = st.columns(2, gap="small")
        with f1:
            sales = st.number_input(
                "Sales per customer ($)",
                min_value=0.0,
                max_value=20000.0,
                value=200.0,
                step=10.0,
            )
            benefit = st.number_input(
                "Benefit per order ($)",
                min_value=-5000.0,
                max_value=10000.0,
                value=30.0,
                step=5.0,
            )
        with f2:
            profit = st.number_input(
                "Order profit ($)",
                min_value=-5000.0,
                max_value=10000.0,
                value=30.0,
                step=5.0,
            )
            total_discount = st.number_input(
                "Total discount ($)",
                min_value=0.0,
                max_value=5000.0,
                value=10.0,
                step=2.0,
            )

        ui_theme.render(
            ui_theme.section_title("3. Timing & size", "Order date components and item counts.")
        )
        t1, t2 = st.columns(2, gap="small")
        with t1:
            order_month = int(
                st.selectbox("Order month", options=list(range(1, 13)), index=5)
            )
            item_count = int(
                st.number_input("Distinct line items", min_value=1, max_value=20, value=1)
            )
        with t2:
            order_dow = int(
                st.selectbox(
                    "Order weekday",
                    options=list(range(7)),
                    index=2,
                    format_func=lambda d: [
                        "Monday",
                        "Tuesday",
                        "Wednesday",
                        "Thursday",
                        "Friday",
                        "Saturday",
                        "Sunday",
                    ][d],
                )
            )
            total_qty = int(
                st.number_input("Total quantity", min_value=1, max_value=50, value=1)
            )

        if sales == 0.0:
            st.warning("Sales is $0.00. Confirm this is intended before scoring.")
        if total_discount > sales and sales > 0:
            st.warning("Total discount exceeds total sales.")

        st.markdown("")
        predict_clicked = st.button("Predict risk", type="primary", width="stretch")

    with result_col:
        ui_theme.render(
            ui_theme.section_title(
                "Prediction assessment",
                "Generated from the sample-trained XGBoost model (uncalibrated probability).",
            )
        )
        if not predict_clicked:
            ui_theme.render(
                ui_theme.empty_state(
                    "Ready to score an order",
                    "Adjust the pre-shipment inputs on the left and click Predict risk to generate:",
                    [
                        "Late-delivery probability (0% to 100%) and threshold decision",
                        "Comparison against the shipping mode's historical late rate",
                        "Risk gauge highlighting the active decision cutoff",
                        "Additive SHAP explanation showing factors pushing toward Late or On-Time",
                    ],
                )
            )
            return

        order = _build_order_from_form(
            shipping_mode=shipping_mode,
            days=days,
            region=region,
            benefit=benefit,
            sales=sales,
            profit=profit,
            order_month=order_month,
            order_dow=order_dow,
            item_count=item_count,
            total_qty=total_qty,
            total_discount=total_discount,
        )

        encoder = pipeline["encoder"]
        model = pipeline["xgb_model"]
        feature_names = pipeline["feature_names"]
        explainer = pipeline.get("xgb_explainer") or ShapExplainer(
            model.model, feature_names
        )

        use_case = PredictSingleOrderUseCase(
            feature_encoder=encoder,
            model=model,
            explainer=explainer,
            risk_threshold=threshold,
        )
        result = use_case.execute(order)
        prob = result.probability
        pred_late = predict_class(prob, threshold=threshold)
        category = classify_risk_category(prob, thresholds=risk_thresholds)
        hist_rate = mode_rates.get(shipping_mode)
        delta = compute_mode_delta(prob, hist_rate)

        local_result = explainer.explain_local(
            encoder.transform([extract_features(order)]).values,
            index=0,
        )
        sorted_shap = sorted(
            local_result.shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True
        )
        top_name, top_value = sorted_shap[0]

        ui_theme.render(
            ui_theme.bottom_line(
                question=f"{shipping_mode} · {days} scheduled {'day' if days == 1 else 'days'}",
                answer=(
                    f"{category} · {prob:.1%} "
                    f"({'Flagged Late' if pred_late else 'On-Time'} at {threshold:.2f})"
                ),
                tone=ui_theme.tone_for_category(category),
                sentences=[
                    _EXPLANATION_BY_CAT.get(category, ""),
                    (
                        f"Top driver: {feature_label(top_name)} "
                        f"({top_value:+.3f} log-odds, pushing "
                        f"{'toward Late' if top_value > 0 else 'toward On-Time'})."
                    ),
                ],
            )
        )

        ui_theme.render(
            ui_theme.kpi_strip(
                [
                    ("Model score", f"{prob:.1%}", f"At cutoff {threshold:.2f}", ui_theme.tone_for_category(category)),
                    ("Hist. mode rate", f"{hist_rate:.1%}" if hist_rate is not None else "N/A", f"{shipping_mode}", "neutral"),
                    ("Delta vs mode", f"{delta:+.1%}" if delta is not None else "N/A", "Model − average", "neutral"),
                ]
            )
        )

        st.plotly_chart(
            risk_gauge(prob, threshold=threshold),
            width="stretch",
            config={"displayModeBar": False},
        )

        pos_sum = sum(v for v in local_result.shap_values.values() if v > 0)
        neg_sum = sum(v for v in local_result.shap_values.values() if v < 0)
        final_lo = local_result.expected_value + pos_sum + neg_sum
        st.caption(
            f"Base log-odds `{local_result.expected_value:+.3f}` + positive `{pos_sum:+.3f}` "
            f"+ negative `{neg_sum:+.3f}` = final `{final_lo:+.3f}`. "
            "Uncalibrated estimate — adjusting the threshold changes the flag, not the probability."
        )

    # Full-width SHAP waterfall & driver list below the workbench
    ui_theme.render(
        ui_theme.section_title(
            "Local SHAP explanation",
            "How each feature shifted this order from the model's average log-odds output.",
        )
    )
    w_col, d_col = st.columns([1.45, 0.85], gap="large")
    with w_col:
        st.plotly_chart(
            shap_waterfall(
                local_result.shap_values, local_result.expected_value, top_n=10
            ),
            width="stretch",
            config={"displayModeBar": False},
        )
    with d_col:
        st.markdown("**Largest contributing features**")
        for feat, val in sorted_shap[:7]:
            direction = "toward Late" if val > 0 else "toward On-Time"
            st.markdown(f"- **{feature_label(feat)}** (`{val:+.3f}`) — {direction}")
        st.caption(
            "SHAP attributions describe how the model weighted historical patterns, not causal proof."
        )
