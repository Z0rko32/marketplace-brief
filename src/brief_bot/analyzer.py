from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "sales.csv"

REQUIRED_COLUMNS = ("DATE", "SKU", "ЗАКАЗЫ", "ВЫРУЧКА", "РЕКЛАМА", "ОСТАТОК")
DRR_THRESHOLD_PCT = 15.0
STOCK_DAYS_WARNING = 7.0
STOCK_DAYS_CRITICAL = 4.0
ORDERS_DROP_THRESHOLD_PCT = -30.0
RESTOCK_TARGET_DAYS = 14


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
    orders_trend: tuple[int, ...]
    revenue: float
    ad_spend: float
    stock: int
    drr_pct: float | None
    avg_daily_orders: float
    days_of_stock: float | None
    orders_delta_pct: float | None
    restock_14d_qty: int | None
    reasons: tuple[str, ...]
    fallback_action: str

    def to_llm_dict(self) -> dict:
        """Факты без готового шаблона действия — LLM сама формулирует рекомендацию по сочетанию метрик."""
        return {
            "sku": self.sku,
            "severity": self.severity,
            "orders": self.orders,
            "orders_trend": list(self.orders_trend),
            "revenue": round(self.revenue),
            "ad_spend": round(self.ad_spend),
            "stock": self.stock,
            "drr_pct": round(self.drr_pct, 1) if self.drr_pct is not None else None,
            "days_of_stock": round(self.days_of_stock, 1) if self.days_of_stock is not None else None,
            "orders_delta_pct": round(self.orders_delta_pct, 0) if self.orders_delta_pct is not None else None,
            "restock_14d_qty": self.restock_14d_qty,
            "reasons": list(self.reasons),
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


def _parse_date(raw: str, today: date | None = None) -> tuple[date, bool]:
    """Return (parsed_date, inferred_year)."""
    value = (raw or "").strip()
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, fmt).date(), False
        except ValueError:
            continue

    # Короткий формат ДД.ММ (как в примере из ТЗ: 06.10)
    parts = value.split(".")
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        day_num, month_num = int(parts[0]), int(parts[1])
        ref = today or date.today()
        year = ref.year
        # Обработка 29.02 в невисокосный год
        for candidate_year in (year, year - 1, year - 2, year - 3):
            try:
                parsed = date(candidate_year, month_num, day_num)
                if candidate_year == year and parsed > ref + timedelta(days=7):
                    try:
                        parsed = date(year - 1, month_num, day_num)
                    except ValueError:
                        pass
                return parsed, True
            except ValueError:
                continue
    raise ValueError(f"Непонятный формат даты: {raw!r}")


def _read_text_with_fallback(path: Path) -> str:
    raw_bytes = path.read_bytes()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Не удалось прочитать {path} в кодировке UTF-8 или Windows-1251")


def _detect_delimiter(sample: str) -> str:
    first_line = next((line for line in sample.splitlines() if line.strip()), "")
    counts = {sep: first_line.count(sep) for sep in (";", "\t", ",")}
    best_sep, best_count = max(counts.items(), key=lambda item: item[1])
    if best_count == 0:
        raise ValueError(
            "Не удалось определить разделитель колонок в CSV. "
            "Используйте запятую (,), точку с запятой (;) или табуляцию."
        )
    return best_sep


def load_sales_csv(csv_path: Path, today: date | None = None) -> list[SalesRow]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV не найден: {path}")

    text = _read_text_with_fallback(path)
    delimiter = _detect_delimiter(text)
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)

    headers = {(h or "").strip().upper() for h in (reader.fieldnames or []) if h}
    missing = [col for col in REQUIRED_COLUMNS if col not in headers]
    if missing:
        raise ValueError(
            f"В файле {path} не хватает обязательных колонок: {', '.join(missing)}. "
            f"Ожидаются: {', '.join(REQUIRED_COLUMNS)}"
        )

    parsed_rows: list[tuple[SalesRow, bool]] = []
    for row_idx, raw in enumerate(reader, start=2):
        normalized = {
            k.strip().upper(): (v.strip() if isinstance(v, str) else "")
            for k, v in raw.items()
            if k is not None
        }
        sku = normalized.get("SKU", "").upper()
        if not sku:
            continue
        dt, inferred_year = _parse_date(normalized.get("DATE", ""), today=today)
        orders = int(round(_parse_number(normalized.get("ЗАКАЗЫ", "0"))))
        revenue = _parse_number(normalized.get("ВЫРУЧКА", "0"))
        ad_spend = _parse_number(normalized.get("РЕКЛАМА", "0"))
        stock = int(round(_parse_number(normalized.get("ОСТАТОК", "0"))))
        if orders < 0 or ad_spend < 0 or stock < 0:
            raise ValueError(
                f"Строка {row_idx} ({sku}): заказы, реклама и остаток не могут быть отрицательными"
            )
        parsed_rows.append((SalesRow(dt, sku, orders, revenue, ad_spend, stock), inferred_year))

    if not parsed_rows:
        raise ValueError(f"В файле {path} нет ни одной строки с данными")

    # Если короткие даты ДД.ММ переходят через Новый год (дек -> янв) внутри одного файла
    inferred_months = {r.dt.month for r, inf in parsed_rows if inf}
    inferred_years = {r.dt.year for r, inf in parsed_rows if inf}
    if 12 in inferred_months and 1 in inferred_months and len(inferred_years) == 1:
        fixed: list[SalesRow] = []
        for r, inf in parsed_rows:
            if inf and r.dt.month == 12:
                fixed.append(SalesRow(date(r.dt.year - 1, r.dt.month, r.dt.day), r.sku, r.orders, r.revenue, r.ad_spend, r.stock))
            else:
                fixed.append(r)
        return fixed

    return [r for r, _ in parsed_rows]


def _aggregate_daily_rows(rows: list[SalesRow]) -> dict[str, list[SalesRow]]:
    """Схлопываем дубликаты (SKU, DATE), например выгрузку с нескольких складов FBO+FBS."""
    grouped: dict[tuple[str, date], list[SalesRow]] = defaultdict(list)
    for row in rows:
        grouped[(row.sku, row.dt)].append(row)

    by_sku: dict[str, list[SalesRow]] = defaultdict(list)
    for (sku, dt), items in grouped.items():
        by_sku[sku].append(
            SalesRow(
                dt=dt,
                sku=sku,
                orders=sum(i.orders for i in items),
                revenue=sum(i.revenue for i in items),
                ad_spend=sum(i.ad_spend for i in items),
                stock=sum(i.stock for i in items),
            )
        )
    for history in by_sku.values():
        history.sort(key=lambda r: r.dt)
    return by_sku


def _calc_restock_qty(avg_orders: float, stock: int) -> int | None:
    if avg_orders <= 0:
        return None
    need = max(0.0, avg_orders * RESTOCK_TARGET_DAYS - stock)
    if need <= 0:
        return None
    # Округляем вверх до 10 шт. для удобства планирования поставки
    return int(((need + 9) // 10) * 10)


def analyze_sales(
    rows: list[SalesRow],
    drr_threshold: float = DRR_THRESHOLD_PCT,
    stock_days_warning: float = STOCK_DAYS_WARNING,
    stock_days_critical: float = STOCK_DAYS_CRITICAL,
    orders_drop_threshold: float = ORDERS_DROP_THRESHOLD_PCT,
) -> AnalysisReport:
    if not rows:
        raise ValueError("Пустой список продаж")

    by_sku = _aggregate_daily_rows(rows)
    latest_date = max(r.dt for r in rows)
    signals: list[SkuSignal] = []
    total_orders = 0
    total_revenue = 0.0
    total_ad_spend = 0.0

    for sku, history in sorted(by_sku.items()):
        last = history[-1]
        prev = history[-2] if len(history) >= 2 else None
        orders_trend = tuple(r.orders for r in history)

        # Пропавший в последний день SKU не подмешиваем в итоги за latest_date
        if last.dt < latest_date:
            signals.append(
                SkuSignal(
                    sku=sku,
                    severity="warning",
                    orders=0,
                    orders_trend=orders_trend,
                    revenue=0.0,
                    ad_spend=0.0,
                    stock=last.stock,
                    drr_pct=None,
                    avg_daily_orders=sum(orders_trend) / len(orders_trend),
                    days_of_stock=None,
                    orders_delta_pct=None,
                    restock_14d_qty=None,
                    reasons=(f"нет данных за {latest_date.strftime('%d.%m.%Y')} (последняя запись {last.dt.strftime('%d.%m.%Y')})",),
                    fallback_action="проверить выгрузку и статус карточки на маркетплейсе",
                )
            )
            continue

        total_orders += last.orders
        total_revenue += last.revenue
        total_ad_spend += last.ad_spend

        avg_orders = sum(orders_trend) / len(orders_trend)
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
        zero_rev_with_ads = False
        high_drr = False
        restock_qty: int | None = None

        # 1. Нулевой остаток (полный out-of-stock), даже если avg_orders == 0
        if last.stock == 0:
            severity = "critical"
            restock_qty = _calc_restock_qty(avg_orders, 0)
            reasons.append("нулевой остаток (out-of-stock)")
            if restock_qty:
                actions.append(f"срочно пополнить остаток (~{restock_qty} шт. на 14 дн.) и остановить рекламу")
            else:
                actions.append("срочно пополнить остаток или скрыть карточку и остановить рекламу")

        # 2. Реклама списывается при нулевой/отрицательной выручке
        if last.revenue <= 0 and last.ad_spend > 0:
            zero_rev_with_ads = True
            severity = "critical"
            if last.orders == 0:
                reasons.append(f"0 заказов при расходе на рекламу {last.ad_spend:.0f} ₽")
            else:
                reasons.append(f"нулевая выручка при расходе на рекламу {last.ad_spend:.0f} ₽")
            actions.append("поставить рекламу на паузу и проверить карточку, цену и отзывы")

        # 3. Доля рекламы в выручке (ДРР)
        if drr_pct is not None and drr_pct > drr_threshold:
            high_drr = True
            reasons.append(f"ДРР {drr_pct:.1f}% (порог {drr_threshold:.0f}%)")
            actions.append("снизить ставки или отключить неэффективные ключи")
            if severity == "ok":
                severity = "warning"

        # 4. Малый запас на складе (если ещё не 0)
        if last.stock > 0 and days_of_stock is not None and days_of_stock < stock_days_warning:
            restock_qty = _calc_restock_qty(avg_orders, last.stock)
            reasons.append(f"остатка на {days_of_stock:.1f} дн. ({last.stock} шт.)")
            qty_hint = f" (~{restock_qty} шт. на 14 дн.)" if restock_qty else ""
            if high_drr:
                actions.append(f"срочно подготовить поставку{qty_hint}")
            else:
                # При здоровом ДРР лучше приподнять цену и сберечь маржу, чем гасить органику
                actions.append(f"приподнять цену для удержания маржи и срочно отгрузить партию{qty_hint}")
            if days_of_stock < stock_days_critical:
                severity = "critical"
            elif severity == "ok":
                severity = "warning"

        # 5. Резкая просадка заказов к предыдущему дню
        if orders_delta_pct is not None and orders_delta_pct <= orders_drop_threshold:
            reasons.append(
                f"заказы {orders_delta_pct:.0f}% к прошлому дню ({prev.orders} → {last.orders})"  # type: ignore[union-attr]
            )
            if not zero_rev_with_ads:
                actions.append("проверить цену, отзывы, позицию в выдаче и остатки по вариантам")
            if severity == "ok":
                severity = "warning"

        if len(reasons) >= 2:
            severity = "critical"

        signals.append(
            SkuSignal(
                sku=sku,
                severity=severity,
                orders=last.orders,
                orders_trend=orders_trend,
                revenue=last.revenue,
                ad_spend=last.ad_spend,
                stock=last.stock,
                drr_pct=drr_pct,
                avg_daily_orders=avg_orders,
                days_of_stock=days_of_stock,
                orders_delta_pct=orders_delta_pct,
                restock_14d_qty=restock_qty,
                reasons=tuple(reasons),
                fallback_action="; ".join(dict.fromkeys(actions)),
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
