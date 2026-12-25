"""Domain entities and value objects for Retail Supply Chain.

Reflects the DataCo dataset structure from EDA (notebooks/eda_initial.ipynb).
Pure Python only — no pandas, numpy, or other external dependencies.
"""

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class Product:
    """A product (SKU) from the DataCo catalog.

    Maps to Product Card Id, Product Category Id, Category Name,
    Product Name, Product Price, Product Status in the dataset.
    Steering: SKU, category, price, lead time.
    """

    product_card_id: str
    """Unique product identifier (SKU)."""
    product_category_id: int
    """Category identifier."""
    category_name: str
    """Human-readable category name."""
    product_name: str
    """Display name of the product."""
    product_price: float
    """Unit price."""
    product_status: str
    """e.g. 'Active', 'Inactive'."""
    lead_time_days: int = 0
    """Optional lead time in days for replenishment (default 0)."""


@dataclass
class OrderItem:
    """A single line item within an order.

    Maps to Order Item Id, Order Item Quantity, Order Item Product Price,
    Order Item Discount, Order Item Profit Ratio, Sales, Order Item Total.
    """

    order_item_id: int
    """Unique line item id within the dataset."""
    product_card_id: str
    """References Product.product_card_id."""
    quantity: int
    """Ordered quantity."""
    unit_price: float
    """Price per unit at time of order."""
    discount: float
    """Discount amount."""
    discount_rate: float
    """Discount rate (e.g. 0.1 for 10%)."""
    profit_ratio: float
    """Profit ratio for this line (e.g. 0.15)."""
    sales: float
    """Total sales (revenue) for this line."""
    item_total: float
    """Total for this line after discount."""


@dataclass
class Order:
    """An order from the DataCo dataset.

    One row in the CSV is one order *item*; multiple rows can share
    the same Order Id. This entity represents the order-level fields
    plus a list of line items.
    Maps to Order Id, order date (DateOrders), Customer Id, Order Region,
    Order Country, Order State, Order Status, Shipping Mode,
    Days for shipment (scheduled), Late_delivery_risk, etc.
    """

    order_id: int
    """Unique order identifier."""
    order_date: datetime
    """Order placement date (from 'order date (DateOrders)')."""
    order_customer_id: int
    """Customer Id."""
    order_region: str
    """Order Region."""
    order_country: str
    """Order Country."""
    order_state: str
    """Order State."""
    order_status: str
    """e.g. 'Complete', 'Pending', 'Canceled' (Order Status)."""
    order_city: str
    """Order City."""
    order_zipcode: str
    """Order Zipcode."""
    shipping_mode: str
    """One of: 'First Class', 'Same Day', 'Second Class', 'Standard Class'."""
    days_for_shipment_scheduled: int
    """Scheduled days for shipment (no leakage)."""
    benefit_per_order: float
    """Benefit per order."""
    sales_per_customer: float
    """Sales per customer."""
    order_profit_per_order: float
    """Order-level profit."""
    items: list[OrderItem] = field(default_factory=list)
    """Line items for this order."""
    late_delivery_risk: int | None = None
    """Binary target (0/1) when labels are present; None if unknown."""


@dataclass(frozen=True)
class MetricsResult:
    """Evaluation metrics for a trained model.

    F1 is the primary metric — accuracy is misleading with 55/45 class split.
    """

    f1: float
    precision: float
    recall: float
    auc_roc: float
    confusion_matrix: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class TrainingResult:
    """Output of a model training run."""

    model_name: str
    metrics: MetricsResult
    feature_importances: dict[str, float]


@dataclass(frozen=True)
class PredictionResult:
    """Output of a single-order prediction with explanation."""

    probability: float
    risk_label: bool
    explanation: dict[str, float]


@dataclass(frozen=True)
class RiskCohort:
    """A cluster of orders sharing similar delivery risk characteristics.

    Created by K-Means clustering on order features. Labels assigned
    post-hoc based on late delivery rate and dominant shipping mode.
    """

    cluster_id: int
    label: str
    size: int
    late_rate: float
    dominant_shipping_mode: str
    avg_scheduled_days: float
    feature_centroid: dict[str, float]
    region_distribution: dict[str, float]


@dataclass(frozen=True)
class RiskThresholds:
    """Non-overlapping probability boundaries for risk categorization.

    Default boundaries:
      - Low Risk:      p < medium_min (0.40)
      - Medium Risk:   medium_min <= p < high_min (0.70)
      - High Risk:     p >= high_min (and < critical_min when enabled)
      - Critical Risk: p >= critical_min (optional; None disables Critical tier)
    """

    medium_min: float = 0.40
    high_min: float = 0.70
    critical_min: float | None = None

    def __post_init__(self) -> None:
        if not (0.0 < self.medium_min < self.high_min < 1.0):
            raise ValueError(
                "Risk thresholds must satisfy 0 < medium_min < high_min < 1."
            )
        if self.critical_min is not None and not (self.high_min < self.critical_min <= 1.0):
            raise ValueError(
                "critical_min must satisfy high_min < critical_min <= 1."
            )


@dataclass(frozen=True)
class ExtendedMetricsResult:
    """Comprehensive classification metrics for model comparison."""

    accuracy: float
    f1: float
    precision: float
    recall: float
    auc_roc: float
    pr_auc: float
    brier_score: float
    flag_rate: float
    confusion_matrix: tuple[tuple[int, ...], ...]
    threshold: float = 0.5


@dataclass(frozen=True)
class ThresholdPoint:
    """Evaluation metrics at a single classification threshold."""

    threshold: float
    precision: float
    recall: float
    f1: float
    flag_rate: float
    tp: int
    fp: int
    fn: int
    tn: int


@dataclass(frozen=True)
class ThresholdAnalysisResult:
    """Threshold sweep output computed strictly on validation data."""

    points: tuple[ThresholdPoint, ...]
    recommended_threshold: float
    selection_criterion: str
    split_used: str = "validation"


@dataclass(frozen=True)
class ErrorAnalysisResult:
    """Breakdown of false positives and false negatives."""

    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int
    fp_by_shipping_mode: dict[str, int]
    fn_by_shipping_mode: dict[str, int]
    total_by_shipping_mode: dict[str, int]
    fp_rate: float
    fn_rate: float


@dataclass(frozen=True)
class BatchPredictionItem:
    """Single scored record produced by batch risk analysis."""

    row_index: int
    order_id: int | str | None
    shipping_mode: str
    order_region: str
    scheduled_days: int
    sales_per_customer: float
    probability: float
    predicted_late: bool
    risk_category: str
    historical_mode_rate: float | None
    delta_vs_mode: float | None
    needs_investigation: bool
