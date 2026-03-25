"""
DCF FCFF Financial Model (Discounted Cash Flow - Free Cash Flow to Firm)
=========================================================================

Model ini menghitung intrinsic value sebuah perusahaan menggunakan:
- FCFF (Free Cash Flow to Firm)
- WACC (Weighted Average Cost of Capital)
- Terminal Value (Gordon Growth Model)

Formula Utama:
  FCFF = EBIT × (1 - Tax Rate) + D&A - ΔWorking Capital - CapEx
  Enterprise Value = Σ [FCFF_t / (1 + WACC)^t] + Terminal Value / (1 + WACC)^n
  Equity Value = Enterprise Value - Net Debt
  Intrinsic Value per Share = Equity Value / Shares Outstanding
"""

from dataclasses import dataclass, field
from typing import List


# ─────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────

@dataclass
class IncomeStatement:
    """Data laporan laba rugi tahunan."""
    year: int
    revenue: float
    ebit: float          # Earnings Before Interest & Tax
    depreciation: float  # D&A (Depreciation & Amortization)
    tax_rate: float      # dalam desimal, contoh: 0.22 = 22%


@dataclass
class BalanceSheet:
    """Data neraca untuk menghitung perubahan Working Capital."""
    year: int
    current_assets: float
    current_liabilities: float
    cash: float = 0.0    # cash dikecualikan dari working capital operasional

    @property
    def net_working_capital(self) -> float:
        return (self.current_assets - self.cash) - self.current_liabilities


@dataclass
class CashFlowStatement:
    """Data arus kas untuk CapEx."""
    year: int
    capex: float  # Capital Expenditure (positif = pengeluaran)


@dataclass
class WACCInputs:
    """Input untuk perhitungan WACC."""
    equity_value: float          # Market Cap
    debt_value: float            # Total utang berbunga
    cost_of_equity: float        # Ke (CAPM atau metode lain)
    cost_of_debt: float          # Kd (pre-tax)
    tax_rate: float              # untuk menghitung Kd after-tax


@dataclass
class DCFInputs:
    """Parameter utama model DCF."""
    projection_years: int        # jumlah tahun proyeksi
    terminal_growth_rate: float  # g (terminal/perpetuity growth rate)
    shares_outstanding: float    # jumlah saham beredar
    net_debt: float              # Total Debt - Cash (untuk bridge ke equity value)


@dataclass
class FCFFResult:
    """Hasil perhitungan FCFF per tahun."""
    year: int
    revenue: float
    ebit: float
    nopat: float               # EBIT × (1 - tax)
    depreciation: float
    delta_working_capital: float
    capex: float
    fcff: float
    discount_factor: float
    pv_fcff: float


@dataclass
class DCFResult:
    """Ringkasan hasil valuasi DCF."""
    fcff_projections: List[FCFFResult]
    wacc: float
    sum_pv_fcff: float
    terminal_value: float
    pv_terminal_value: float
    enterprise_value: float
    net_debt: float
    equity_value: float
    shares_outstanding: float
    intrinsic_value_per_share: float


# ─────────────────────────────────────────────
# Core Functions
# ─────────────────────────────────────────────

def calculate_wacc(inputs: WACCInputs) -> float:
    """
    WACC = (E/V) × Ke + (D/V) × Kd × (1 - t)

    Args:
        inputs: WACCInputs berisi struktur modal dan biaya modal

    Returns:
        WACC dalam desimal
    """
    total_value = inputs.equity_value + inputs.debt_value
    weight_equity = inputs.equity_value / total_value
    weight_debt = inputs.debt_value / total_value
    cost_of_debt_after_tax = inputs.cost_of_debt * (1 - inputs.tax_rate)

    wacc = (weight_equity * inputs.cost_of_equity) + (weight_debt * cost_of_debt_after_tax)
    return wacc


def calculate_fcff(
    income: IncomeStatement,
    balance_current: BalanceSheet,
    balance_prior: BalanceSheet,
    cashflow: CashFlowStatement,
) -> float:
    """
    FCFF = NOPAT + D&A - ΔNWC - CapEx
    NOPAT = EBIT × (1 - Tax Rate)
    ΔNWC  = NWC_t - NWC_(t-1)

    Args:
        income: data income statement tahun berjalan
        balance_current: neraca tahun berjalan
        balance_prior: neraca tahun sebelumnya
        cashflow: data capex tahun berjalan

    Returns:
        FCFF untuk tahun tersebut
    """
    nopat = income.ebit * (1 - income.tax_rate)
    delta_nwc = balance_current.net_working_capital - balance_prior.net_working_capital
    fcff = nopat + income.depreciation - delta_nwc - cashflow.capex
    return fcff


def calculate_terminal_value(last_fcff: float, wacc: float, growth_rate: float) -> float:
    """
    Terminal Value (Gordon Growth Model):
    TV = FCFF_(n+1) / (WACC - g)
       = FCFF_n × (1 + g) / (WACC - g)

    Args:
        last_fcff: FCFF tahun terakhir proyeksi
        wacc: Weighted Average Cost of Capital
        growth_rate: tingkat pertumbuhan perpetuitas (g)

    Returns:
        Terminal Value
    """
    if wacc <= growth_rate:
        raise ValueError(
            f"WACC ({wacc:.2%}) harus lebih besar dari terminal growth rate ({growth_rate:.2%})"
        )
    fcff_next = last_fcff * (1 + growth_rate)
    return fcff_next / (wacc - growth_rate)


def run_dcf_model(
    income_statements: List[IncomeStatement],
    balance_sheets: List[BalanceSheet],
    cashflow_statements: List[CashFlowStatement],
    wacc_inputs: WACCInputs,
    dcf_inputs: DCFInputs,
) -> DCFResult:
    """
    Jalankan model DCF FCFF secara penuh.

    Args:
        income_statements: list IS yang sudah diurutkan per tahun
        balance_sheets: list neraca yang sudah diurutkan per tahun (termasuk tahun base)
        cashflow_statements: list CFS yang sudah diurutkan per tahun
        wacc_inputs: parameter WACC
        dcf_inputs: parameter DCF (projection years, terminal growth, dll.)

    Returns:
        DCFResult berisi semua hasil perhitungan
    """
    wacc = calculate_wacc(wacc_inputs)

    fcff_projections: List[FCFFResult] = []

    for i, (income, cashflow) in enumerate(zip(income_statements, cashflow_statements)):
        balance_current = balance_sheets[i + 1]  # index 0 = tahun base
        balance_prior = balance_sheets[i]

        nopat = income.ebit * (1 - income.tax_rate)
        delta_nwc = balance_current.net_working_capital - balance_prior.net_working_capital
        fcff = nopat + income.depreciation - delta_nwc - cashflow.capex

        t = i + 1
        discount_factor = 1 / (1 + wacc) ** t
        pv_fcff = fcff * discount_factor

        fcff_projections.append(FCFFResult(
            year=income.year,
            revenue=income.revenue,
            ebit=income.ebit,
            nopat=nopat,
            depreciation=income.depreciation,
            delta_working_capital=delta_nwc,
            capex=cashflow.capex,
            fcff=fcff,
            discount_factor=discount_factor,
            pv_fcff=pv_fcff,
        ))

    sum_pv_fcff = sum(r.pv_fcff for r in fcff_projections)

    last_fcff = fcff_projections[-1].fcff
    n = dcf_inputs.projection_years
    terminal_value = calculate_terminal_value(last_fcff, wacc, dcf_inputs.terminal_growth_rate)
    pv_terminal_value = terminal_value / (1 + wacc) ** n

    enterprise_value = sum_pv_fcff + pv_terminal_value
    equity_value = enterprise_value - dcf_inputs.net_debt
    intrinsic_value = equity_value / dcf_inputs.shares_outstanding

    return DCFResult(
        fcff_projections=fcff_projections,
        wacc=wacc,
        sum_pv_fcff=sum_pv_fcff,
        terminal_value=terminal_value,
        pv_terminal_value=pv_terminal_value,
        enterprise_value=enterprise_value,
        net_debt=dcf_inputs.net_debt,
        equity_value=equity_value,
        shares_outstanding=dcf_inputs.shares_outstanding,
        intrinsic_value_per_share=intrinsic_value,
    )


# ─────────────────────────────────────────────
# Report Printer
# ─────────────────────────────────────────────

def fmt(value: float, prefix: str = "Rp", decimals: int = 0) -> str:
    """Format angka menjadi string dengan ribuan separator."""
    formatted = f"{abs(value):,.{decimals}f}"
    sign = "-" if value < 0 else ""
    return f"{sign}{prefix} {formatted}"


def print_report(result: DCFResult, company_name: str = "PT Contoh Tbk") -> None:
    """Cetak laporan hasil valuasi DCF ke konsol."""
    sep = "=" * 80
    line = "-" * 80

    print(f"\n{sep}")
    print(f"  DCF FCFF VALUATION REPORT — {company_name}")
    print(sep)

    # ── WACC ──────────────────────────────────
    print(f"\n{'WACC (Weighted Average Cost of Capital)':.<45} {result.wacc:.4%}")

    # ── FCFF Projection Table ─────────────────
    print(f"\n{line}")
    header = (
        f"{'Tahun':>6} {'Revenue':>14} {'EBIT':>14} {'NOPAT':>14} "
        f"{'D&A':>10} {'ΔNWC':>10} {'CapEx':>10} {'FCFF':>14} {'PV FCFF':>14}"
    )
    print(header)
    print(line)

    for r in result.fcff_projections:
        print(
            f"{r.year:>6} "
            f"{r.revenue:>14,.0f} "
            f"{r.ebit:>14,.0f} "
            f"{r.nopat:>14,.0f} "
            f"{r.depreciation:>10,.0f} "
            f"{r.delta_working_capital:>10,.0f} "
            f"{r.capex:>10,.0f} "
            f"{r.fcff:>14,.0f} "
            f"{r.pv_fcff:>14,.0f}"
        )

    print(line)

    # ── Valuation Bridge ──────────────────────
    print(f"\n{'── VALUATION BRIDGE ':─<80}")
    print(f"  {'Sum PV of FCFF':.<45} {fmt(result.sum_pv_fcff)}")
    print(f"  {'Terminal Value (TV)':.<45} {fmt(result.terminal_value)}")
    print(f"  {'PV of Terminal Value':.<45} {fmt(result.pv_terminal_value)}")
    print(f"  {'─' * 55}")
    print(f"  {'Enterprise Value':.<45} {fmt(result.enterprise_value)}")
    print(f"  {'(-) Net Debt':.<45} {fmt(result.net_debt)}")
    print(f"  {'─' * 55}")
    print(f"  {'Equity Value':.<45} {fmt(result.equity_value)}")
    print(f"  {'Shares Outstanding':.<45} {result.shares_outstanding:,.0f} lembar")
    print(f"  {'─' * 55}")
    print(f"  {'► Intrinsic Value per Share':.<45} {fmt(result.intrinsic_value_per_share, 'Rp', 2)}")
    print(f"\n{sep}\n")


# ─────────────────────────────────────────────
# Example: PT Maju Bersama Tbk
# ─────────────────────────────────────────────

def main():
    """
    Contoh penggunaan model dengan data fiktif PT Maju Bersama Tbk.
    Semua angka dalam jutaan Rupiah (IDR), kecuali dinyatakan lain.
    """

    # ── Proyeksi 5 tahun (2024–2028) ──────────
    income_statements = [
        IncomeStatement(year=2024, revenue=10_000, ebit=2_000, depreciation=400, tax_rate=0.22),
        IncomeStatement(year=2025, revenue=11_000, ebit=2_250, depreciation=440, tax_rate=0.22),
        IncomeStatement(year=2026, revenue=12_100, ebit=2_530, depreciation=484, tax_rate=0.22),
        IncomeStatement(year=2027, revenue=13_310, ebit=2_850, depreciation=530, tax_rate=0.22),
        IncomeStatement(year=2028, revenue=14_641, ebit=3_200, depreciation=580, tax_rate=0.22),
    ]

    # index 0 = tahun base (2023), index 1–5 = tahun proyeksi
    balance_sheets = [
        BalanceSheet(year=2023, current_assets=3_000, current_liabilities=1_200, cash=500),
        BalanceSheet(year=2024, current_assets=3_300, current_liabilities=1_320, cash=550),
        BalanceSheet(year=2025, current_assets=3_630, current_liabilities=1_452, cash=605),
        BalanceSheet(year=2026, current_assets=3_993, current_liabilities=1_597, cash=665),
        BalanceSheet(year=2027, current_assets=4_392, current_liabilities=1_757, cash=730),
        BalanceSheet(year=2028, current_assets=4_831, current_liabilities=1_933, cash=803),
    ]

    cashflow_statements = [
        CashFlowStatement(year=2024, capex=600),
        CashFlowStatement(year=2025, capex=660),
        CashFlowStatement(year=2026, capex=726),
        CashFlowStatement(year=2027, capex=798),
        CashFlowStatement(year=2028, capex=880),
    ]

    # ── WACC Inputs ───────────────────────────
    wacc_inputs = WACCInputs(
        equity_value=15_000,    # Market Cap
        debt_value=5_000,       # Total interest-bearing debt
        cost_of_equity=0.12,    # 12% (via CAPM)
        cost_of_debt=0.09,      # 9% pre-tax
        tax_rate=0.22,
    )

    # ── DCF Parameters ────────────────────────
    dcf_inputs = DCFInputs(
        projection_years=5,
        terminal_growth_rate=0.03,   # 3% perpetuity growth
        shares_outstanding=1_000,    # 1 miliar lembar saham
        net_debt=3_500,              # Total Debt - Cash
    )

    # ── Run Model ─────────────────────────────
    result = run_dcf_model(
        income_statements=income_statements,
        balance_sheets=balance_sheets,
        cashflow_statements=cashflow_statements,
        wacc_inputs=wacc_inputs,
        dcf_inputs=dcf_inputs,
    )

    print_report(result, company_name="PT Maju Bersama Tbk")

    # ── Sensitivity Analysis: WACC vs Terminal Growth ──
    print("SENSITIVITY ANALYSIS — Intrinsic Value per Share")
    print("  (WACC baris, Terminal Growth Rate kolom)\n")

    wacc_range = [0.08, 0.09, 0.10, 0.11, 0.12]
    tgr_range  = [0.01, 0.02, 0.03, 0.04, 0.05]

    header_cols = "".join(f"  {g:.0%}   " for g in tgr_range)
    label = "WACC \\ TGR"
    print(f"  {label:>12} {header_cols}")
    print("  " + "─" * (12 + len(wacc_range) * 10))

    for w in wacc_range:
        row = f"  {w:.2%}       "
        for g in tgr_range:
            try:
                # Override WACC dengan menggunakan struktur modal yang sama
                # tapi cost of equity disesuaikan agar WACC = w
                adjusted_inputs = WACCInputs(
                    equity_value=wacc_inputs.equity_value,
                    debt_value=wacc_inputs.debt_value,
                    cost_of_equity=w,   # simplified: set Ke = target WACC
                    cost_of_debt=wacc_inputs.cost_of_debt,
                    tax_rate=wacc_inputs.tax_rate,
                )
                # Recalculate menggunakan WACC langsung
                tv = calculate_terminal_value(
                    result.fcff_projections[-1].fcff, w, g
                )
                pv_tv = tv / (1 + w) ** dcf_inputs.projection_years
                sum_pv = sum(
                    r.fcff / (1 + w) ** (i + 1)
                    for i, r in enumerate(result.fcff_projections)
                )
                eq_val = (sum_pv + pv_tv) - dcf_inputs.net_debt
                iv = eq_val / dcf_inputs.shares_outstanding
                row += f" {iv:>8,.1f}"
            except ValueError:
                row += f" {'N/A':>8}"
        print(row)

    print()


if __name__ == "__main__":
    main()
