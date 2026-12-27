from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

DRR_THRESHOLD_PCT = 15.0
STOCK_DAYS_WARNING = 7.0
STOCK_DAYS_CRITICAL = 4.0
ORDERS_DROP_THRESHOLD_PCT = -30.0


@dataclass(frozen=True)
class SalesRow:
    dt: date
    sku: str
    orders: int
    revenue: float
    ad_spend: float
    stock: int


@dataclass(frozen=True)
class SkuSignal:
    sku: str
    severity: str  # "critical" | "warning" | "ok"
    orders: int
    revenue: float
    ad_spend: float
    stock: int
    drr_pct: float | None
    avg_daily_orders: float
    days_of_stock: float | None
    orders_delta_pct: float | None
    reasons: tuple[str, ...]
    action: str

    def to_dict(self) -> dict:
        return {
            "sku": self.sku,
            "severity": self.severity,
            "orders": self.orders,
            "revenue": round(self.revenue, 2),
            "ad_spend": round(self.ad_spend, 2),
            "stock": self.stock,
            "drr_pct": round(self.drr_pct, 1) if self.drr_pct is not None else None,
            "avg_daily_orders": round(self.avg_daily_orders, 1),
            "days_of_stock": round(self.days_of_stock, 1) if self.days_of_stock is not None else None,
            "orders_delta_pct": round(self.orders_delta_pct, 1) if self.orders_delta_pct is not None else None,
            "reasons": list(self.reasons),
            "action": self.action,
        }


@dataclass(frozen=True)
class AnalysisReport:
    report_date: str
    total_skus: int
    total_orders: int
    total_revenue: float
    total_ad_spend: float
    overall_drr_pct: float | None
    signals: tuple[SkuSignal, ...]

    @property
    def critical(self) -> list[SkuSignal]:
        return [s for s in self.signals if s.severity == "critical"]

    @property
    def warning(self) -> list[SkuSignal]:
        return [s for s in self.signals if s.severity == "warning"]

    @property
    def ok(self) -> list[SkuSignal]:
        return [s for s in self.signals if s.severity == "ok"]

    @property
    def problem_signals(self) -> list[SkuSignal]:
        return self.critical + self.warning

    @property
    def all_skus(self) -> set[str]:
        return {s.sku for s in self.signals}

    @property
    def ok_skus(self) -> set[str]:
        return {s.sku for s in self.ok}

    @property
    def critical_skus(self) -> set[str]:
        return {s.sku for s in self.critical}

    @property
    def warning_skus(self) -> set[str]:
        return {s.sku for s in self.warning}


def _parse_number(raw: str) -> float:
    cleaned = (raw or "").replace("\u00a0", "").replace(" ", "").replace(",", ".").strip()
    if not cleaned:
        return 0.0
    return float(cleaned)


def _parse_date(raw: str) -> date:
    value = (raw or "").strip()
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    # Поддержка короткого формата ДД.ММ (как в примере из ТЗ: 06.10)
    try:
        return datetime.strptime(f"{value}.{date.today().year}", "%d.%m.%Y").date()
    except ValueError as exc:
        raise ValueError(f"Непонятный формат даты: {raw!r}") from exc


def _detect_delimiter(sample: str) -> str:
    first_line = sample.splitlines()[0] if sample else ""
    if first_line.count(";") >= 3:
        return ";"
    if first_line.count("\t") >= 3:
        return "\t"
    return ","


def load_sales_csv(csv_path: Path) -> list[SalesRow]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV не найден: {path}")
    text = path.read_text(encoding="utf-8-sig")
    delimiter = _detect_delimiter(text)
    rows: list[SalesRow] = []
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    for raw in reader:
        normalized = {(k or "").strip().upper(): (v or "").strip() for k, v in raw.items()}
        sku = normalized.get("SKU", "").upper()
        if not sku:
            continue
        rows.append(
            SalesRow(
                dt=_parse_date(normalized.get("DATE", "")),
                sku=sku,
                orders=int(round(_parse_number(normalized.get("ЗАКАЗЫ", "0")))),
                revenue=_parse_number(normalized.get("ВЫРУЧКА", "0")),
                ad_spend=_parse_number(normalized.get("РЕКЛАМА", "0")),
                stock=int(round(_parse_number(normalized.get("ОСТАТОК", "0")))),
            )
        )
    if not rows:
        raise ValueError(f"В файле {path} нет ни одной строки с данными")
    return rows


def analyze_sales(
    rows: list[SalesRow],
    drr_threshold: float = DRR_THRESHOLD_PCT,
    stock_days_warning: float = STOCK_DAYS_WARNING,
    stock_days_critical: float = STOCK_DAYS_CRITICAL,
    orders_drop_threshold: float = ORDERS_DROP_THRESHOLD_PCT,
) -> AnalysisReport:
    if not rows:
        raise ValueError("Пустой список продаж")

    by_sku: dict[str, list[SalesRow]] = defaultdict(list)
    for row in rows:
        by_sku[row.sku].append(row)

    latest_date = max(r.dt for r in rows)
    signals: list[SkuSignal] = []
    total_orders = 0
    total_revenue = 0.0
    total_ad_spend = 0.0

    for sku, history in sorted(by_sku.items()):
        history.sort(key=lambda r: r.dt)
        last = history[-1]
        prev = history[-2] if len(history) >= 2 else None

        total_orders += last.orders
        total_revenue += last.revenue
        total_ad_spend += last.ad_spend

        avg_orders = sum(r.orders for r in history) / len(history)
        days_of_stock = (last.stock / avg_orders) if avg_orders > 0 else None
        drr_pct = (last.ad_spend / last.revenue * 100.0) if last.revenue > 0 else None
        orders_delta_pct = (
            ((last.orders - prev.orders) / prev.orders * 100.0)
            if prev is not None and prev.orders > 0
            else None
        )

        reasons: list[str] = []
        actions: list[str] = []
        severity = "ok"
        zero_with_ads = False

        # 1. Краевой кейс: реклама списывается при нулевых заказах и выручке
        if last.revenue == 0 and last.orders == 0 and last.ad_spend > 0:
            zero_with_ads = True
            severity = "critical"
            reasons.append(f"0 заказов при расходе на рекламу {last.ad_spend:.0f} ₽")
            actions.append("поставить рекламу на паузу и проверить карточку, цену и отзывы")

        # 2. Доля рекламы в выручке (ДРР)
        if drr_pct is not None and drr_pct > drr_threshold:
            reasons.append(f"ДРР {drr_pct:.1f}% (порог {drr_threshold:.0f}%)")
            actions.append("снизить ставки или отключить неэффективные ключи")
            if severity == "ok":
                severity = "warning"

        # 3. Запас товара на складе
        if days_of_stock is not None and days_of_stock < stock_days_warning:
            reasons.append(f"остатка на {days_of_stock:.1f} дн. ({last.stock} шт.)")
            actions.append("ускорить поставку и при критическом остатке притормозить рекламу")
            if days_of_stock < stock_days_critical:
                severity = "critical"
            elif severity == "ok":
                severity = "warning"

        # 4. Резкая просадка заказов к предыдущему дню
        if orders_delta_pct is not None and orders_delta_pct <= orders_drop_threshold:
            reasons.append(
                f"заказы {orders_delta_pct:.0f}% к прошлому дню ({prev.orders} → {last.orders})"  # type: ignore[union-attr]
            )
            if not zero_with_ads:
                actions.append("проверить цену, отзывы, позицию в выдаче и остатки по вариантам")
            if severity == "ok":
                severity = "warning"

        # Два и более сработавших правила на одном товаре — всегда critical
        if len(reasons) >= 2:
            severity = "critical"

        signals.append(
            SkuSignal(
                sku=sku,
                severity=severity,
                orders=last.orders,
                revenue=last.revenue,
                ad_spend=last.ad_spend,
                stock=last.stock,
                drr_pct=drr_pct,
                avg_daily_orders=avg_orders,
                days_of_stock=days_of_stock,
                orders_delta_pct=orders_delta_pct,
                reasons=tuple(reasons),
                action="; ".join(dict.fromkeys(actions)),
            )
        )

    order = {"critical": 0, "warning": 1, "ok": 2}
    signals.sort(key=lambda s: (order[s.severity], s.sku))
    overall_drr = (total_ad_spend / total_revenue * 100.0) if total_revenue > 0 else None

    return AnalysisReport(
        report_date=latest_date.strftime("%d.%m.%Y"),
        total_skus=len(signals),
        total_orders=total_orders,
        total_revenue=total_revenue,
        total_ad_spend=total_ad_spend,
        overall_drr_pct=overall_drr,
        signals=tuple(signals),
    )
