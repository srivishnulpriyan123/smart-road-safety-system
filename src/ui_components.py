"""Reusable, theme-aware SaaS UI components for the Smart Road Safety System.

Designed to look vibrant, crisp, and elevated in Light mode (soft blue-grey
background `#F3F6FC`, white cards `#FFFFFF`, blue/indigo accents) while
remaining readable and cohesive in Dark mode by layering restrained RGBA tints
over Streamlit's CSS custom properties (`--secondary-background-color`,
`--text-color`, `--background-color`).
"""

import html
from typing import Iterable, Sequence

import streamlit as st

from src.config import (
    BADGE_PLACEHOLDER,
    BADGE_STYLES,
    DISCLAIMER_TEXT,
    RISK_CAUTION,
    RISK_DANGER,
    RISK_META,
    RISK_SAFE,
)

# Restrained accent palette matching the requested design system.
KPI_ACCENTS = {
    "blue": {
        "color": "#2563EB",
        "bg": "rgba(37, 99, 235, 0.085)",
        "icon_bg": "rgba(37, 99, 235, 0.13)",
        "border": "rgba(37, 99, 235, 0.24)",
    },
    "indigo": {
        "color": "#6366F1",
        "bg": "rgba(99, 102, 241, 0.085)",
        "icon_bg": "rgba(99, 102, 241, 0.13)",
        "border": "rgba(99, 102, 241, 0.24)",
    },
    "green": {
        "color": "#16A34A",
        "bg": "rgba(22, 163, 74, 0.085)",
        "icon_bg": "rgba(22, 163, 74, 0.13)",
        "border": "rgba(22, 163, 74, 0.26)",
    },
    "amber": {
        "color": "#D97706",
        "bg": "rgba(217, 119, 6, 0.09)",
        "icon_bg": "rgba(217, 119, 6, 0.14)",
        "border": "rgba(217, 119, 6, 0.28)",
    },
    "red": {
        "color": "#DC2626",
        "bg": "rgba(220, 38, 38, 0.09)",
        "icon_bg": "rgba(220, 38, 38, 0.14)",
        "border": "rgba(220, 38, 38, 0.28)",
    },
    "slate": {
        "color": "#64748B",
        "bg": "rgba(100, 116, 139, 0.075)",
        "icon_bg": "rgba(100, 116, 139, 0.13)",
        "border": "rgba(100, 116, 139, 0.24)",
    },
}

# Crisp 16px Lucide-style inline SVG icons (currentColor for theme safety).
_ICON_PATHS = {
    "video": '<polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>',
    "film": '<rect x="2" y="2" width="20" height="20" rx="2.18" ry="2.18"/><line x1="7" y1="2" x2="7" y2="22"/><line x1="17" y1="2" x2="17" y2="22"/><line x1="2" y1="12" x2="22" y2="12"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "maximize": '<polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "radar": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/><line x1="12" y1="3" x2="12" y2="12"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "person": '<circle cx="12" cy="5" r="3"/><path d="M12 8v6"/><path d="m9 21 3-7 3 7"/><path d="m6 11 6 1 6-1"/>',
    "car": '<path d="M14 16H9m10 0h3v-3.15a1 1 0 0 0-.84-.99L16 11l-2.7-3.6a1 1 0 0 0-.8-.4H5.24a2 2 0 0 0-1.8 1.1l-.8 1.63A6 6 0 0 0 2 12.42V16h2"/><circle cx="6.5" cy="16.5" r="2.5"/><circle cx="16.5" cy="16.5" r="2.5"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "map_pin": '<path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/>',
    "navigation": '<polygon points="3 11 22 2 13 21 11 13 3 11"/>',
}


def icon_svg(name: str, size: int = 16) -> str:
    """Return a clean inline Lucide-style SVG icon string."""
    body = _ICON_PATHS.get(name)
    if not body:
        return ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    )


def inject_custom_css() -> None:
    """Apply cohesive, elevated Light/Dark-safe SaaS styling."""
    st.markdown(
        """
        <style>
        /* --- Global Layout & Typography --- */
        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2.35rem;
            max-width: 1260px;
        }
        h1, h2, h3, h4 {
            letter-spacing: -0.02em;
            color: var(--text-color);
        }
        h3 {
            font-weight: 700;
        }
        h4 {
            font-weight: 650;
            font-size: 1.04rem;
            margin-top: 0.75rem;
        }

        /* --- Elevated Containers, Forms & Expanders --- */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--secondary-background-color);
            border: 1px solid rgba(100, 116, 139, 0.22) !important;
            border-radius: 14px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 6px 18px rgba(37, 99, 235, 0.045);
            padding: 0.9rem 1.05rem;
        }
        [data-testid="stForm"] {
            background: var(--secondary-background-color);
            border: 1px solid rgba(100, 116, 139, 0.22);
            border-radius: 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 6px 18px rgba(37, 99, 235, 0.04);
            padding: 1.1rem 1.2rem;
        }
        [data-testid="stExpander"] {
            background: var(--secondary-background-color);
            border-radius: 12px;
            border: 1px solid rgba(100, 116, 139, 0.22);
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            overflow: hidden;
        }
        [data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid rgba(100, 116, 139, 0.22);
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        /* --- File Uploader Dropzone --- */
        [data-testid="stFileUploaderDropzone"] {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.055), rgba(99, 102, 241, 0.04));
            border: 1.5px dashed rgba(37, 99, 235, 0.42);
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            transition: border-color 0.16s ease, background 0.16s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #2563EB;
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.095), rgba(99, 102, 241, 0.065));
        }

        /* --- Buttons --- */
        .stButton > button,
        .stFormSubmitButton > button {
            border-radius: 9px;
            font-weight: 600;
            min-height: 2.5rem;
            transition: transform 0.12s ease, box-shadow 0.14s ease, border-color 0.14s ease, background 0.14s ease;
        }
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"],
        .stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] {
            background: linear-gradient(135deg, #2563EB, #3B6EF5) !important;
            border-color: #2563EB !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.28);
        }
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover,
        .stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            background: linear-gradient(135deg, #1D4ED8, #2563EB) !important;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35);
            transform: translateY(-1px);
        }
        .stButton > button[kind="secondary"]:hover,
        .stButton > button[data-testid="stBaseButton-secondary"]:hover {
            border-color: var(--primary-color, #2563EB);
            color: var(--primary-color, #2563EB);
        }

        /* --- Native Metrics Fallback Styling --- */
        [data-testid="stMetricValue"] {
            font-variant-numeric: tabular-nums;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.05), var(--secondary-background-color) 65%);
            border: 1px solid rgba(100, 116, 139, 0.22);
            border-top: 3px solid #2563EB;
            border-radius: 12px;
            padding: 0.72rem 0.9rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.76rem;
            font-weight: 600;
            opacity: 0.78;
        }

        /* --- Elevated Hero Header --- */
        .srs-hero {
            padding: 1.2rem 1.45rem;
            border-radius: 14px;
            border: 1px solid rgba(37, 99, 235, 0.22);
            border-left: 5px solid #2563EB;
            background: linear-gradient(
                120deg,
                rgba(37, 99, 235, 0.095) 0%,
                rgba(99, 102, 241, 0.065) 45%,
                var(--secondary-background-color) 100%
            );
            color: var(--text-color);
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.045), 0 8px 22px rgba(37, 99, 235, 0.07);
            margin-bottom: 1.15rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .srs-hero h1 {
            margin: 0 0 0.2rem 0;
            font-size: 1.56rem;
            font-weight: 800;
            color: var(--text-color);
            line-height: 1.22;
            letter-spacing: -0.025em;
        }
        .srs-hero p {
            margin: 0;
            font-size: 0.92rem;
            color: var(--text-color);
            opacity: 0.78;
        }

        /* --- Pills & Badges --- */
        .srs-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.28rem;
            padding: 0.22rem 0.66rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.015em;
            line-height: 1.3;
            vertical-align: middle;
            white-space: nowrap;
        }
        .srs-stage-pill {
            color: var(--primary-color, #2563EB);
            background: rgba(37, 99, 235, 0.11);
            border: 1px solid rgba(37, 99, 235, 0.30);
            padding: 0.28rem 0.78rem;
        }

        /* --- Standard Cards & Colorful KPI Cards --- */
        .srs-card {
            padding: 0.95rem 1.08rem;
            border-radius: 13px;
            border: 1px solid rgba(100, 116, 139, 0.22);
            background: var(--secondary-background-color);
            color: var(--text-color);
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 6px 16px rgba(37, 99, 235, 0.04);
            margin-bottom: 0.75rem;
            height: 100%;
            box-sizing: border-box;
            transition: box-shadow 0.15s ease, transform 0.15s ease, border-color 0.15s ease;
        }
        .srs-card:hover {
            box-shadow: 0 3px 8px rgba(15, 23, 42, 0.07), 0 10px 22px rgba(37, 99, 235, 0.08);
            transform: translateY(-1px);
        }
        .srs-kpi-card {
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-height: 112px;
        }
        .srs-kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.45rem;
            margin-bottom: 0.35rem;
        }
        .srs-kpi-icon {
            width: 30px;
            height: 30px;
            border-radius: 8px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .srs-kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.74;
            line-height: 1.25;
        }
        .srs-kpi-value {
            font-size: 1.42rem;
            font-weight: 800;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.16rem;
            color: var(--text-color);
            line-height: 1.2;
            letter-spacing: -0.02em;
            word-break: break-word;
            overflow-wrap: anywhere;
        }
        .srs-kpi-sub {
            font-size: 0.79rem;
            opacity: 0.74;
            color: var(--text-color);
            line-height: 1.3;
        }

        /* Responsive zero-flicker KPI grid (used inside live Road Monitoring loop) */
        .srs-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 0.7rem;
            margin: 0.35rem 0 0.55rem 0;
        }
        .srs-kpi-grid .srs-card {
            margin-bottom: 0;
        }
        .srs-kpi-grid-compact {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }

        /* --- Empty / Placeholder States --- */
        .srs-placeholder-frame {
            border: 1.5px dashed rgba(37, 99, 235, 0.34);
            border-radius: 14px;
            padding: 2.2rem 1.35rem;
            text-align: center;
            background: linear-gradient(
                145deg,
                rgba(37, 99, 235, 0.055) 0%,
                rgba(99, 102, 241, 0.04) 55%,
                var(--secondary-background-color) 100%
            );
            color: var(--text-color);
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            margin: 0.45rem 0 0.95rem 0;
        }

        /* --- Risk & Alert Banners --- */
        .srs-risk-banner {
            padding: 0.95rem 1.15rem;
            border-radius: 13px;
            margin: 0.35rem 0 0.85rem 0;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.055);
        }

        /* --- Virtual Roadside Signal --- */
        .srs-signal-wrap {
            display: flex;
            align-items: center;
            gap: 1.2rem;
            flex-wrap: wrap;
            padding: 1rem 1.2rem;
            border-radius: 13px;
            color: var(--text-color);
            height: 100%;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.055);
        }
        .srs-signal-box {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.5rem;
            width: 72px;
            padding: 0.65rem 0.45rem;
            border-radius: 18px;
            background: #172033;
            border: 1.5px solid #334155;
            box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.35);
            margin: 0 auto;
            flex-shrink: 0;
        }
        .srs-lamp {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            border: 1.5px solid rgba(255, 255, 255, 0.16);
        }

        /* --- Sidebar Clickable Navigation Menu (Light & Dark Safe) --- */
        [data-testid="stSidebar"] hr {
            margin: 0.85rem 0;
            border-color: rgba(37, 99, 235, 0.16);
        }
        [data-testid="stSidebar"] .stButton {
            margin-bottom: 0.24rem;
        }
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 10px !important;
            padding: 0.6rem 0.88rem !important;
            min-height: 2.6rem !important;
            font-size: 0.9rem !important;
            gap: 0.58rem !important;
            border: 1px solid transparent !important;
            box-shadow: none !important;
            transform: none !important;
            transition: background 0.14s ease, border-color 0.14s ease, color 0.14s ease;
        }
        [data-testid="stSidebar"] .stButton > button > div {
            justify-content: flex-start !important;
            width: 100%;
        }
        /* Inactive menu items */
        [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-tertiary"],
        [data-testid="stSidebar"] .stButton > button[kind="tertiary"] {
            background: transparent !important;
            color: var(--text-color) !important;
            font-weight: 500 !important;
            opacity: 0.86;
        }
        [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-tertiary"]:hover,
        [data-testid="stSidebar"] .stButton > button[kind="tertiary"]:hover {
            background: rgba(37, 99, 235, 0.085) !important;
            border-color: rgba(37, 99, 235, 0.18) !important;
            color: var(--primary-color, #2563EB) !important;
            opacity: 1;
        }
        [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-tertiary"]:hover *,
        [data-testid="stSidebar"] .stButton > button[kind="tertiary"]:hover * {
            color: var(--primary-color, #2563EB) !important;
            fill: var(--primary-color, #2563EB) !important;
        }
        /* Active menu item: soft blue fill, theme-aware blue icon/text, crisp left bar */
        [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"],
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, rgba(37, 99, 235, 0.16), rgba(99, 102, 241, 0.08)) !important;
            color: var(--primary-color, #2563EB) !important;
            border-color: rgba(37, 99, 235, 0.28) !important;
            box-shadow: inset 3.5px 0 0 var(--primary-color, #2563EB), 0 1px 3px rgba(37, 99, 235, 0.08) !important;
            font-weight: 650 !important;
        }
        [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] *,
        [data-testid="stSidebar"] .stButton > button[kind="primary"] * {
            color: var(--primary-color, #2563EB) !important;
            fill: var(--primary-color, #2563EB) !important;
        }
        [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:hover,
        [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
            background: linear-gradient(90deg, rgba(37, 99, 235, 0.22), rgba(99, 102, 241, 0.12)) !important;
        }
        .srs-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.25rem 0.1rem 0.2rem 0.1rem;
        }
        .srs-brand-icon {
            width: 40px;
            height: 40px;
            border-radius: 11px;
            background: linear-gradient(135deg, #2563EB, #6366F1);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.3);
            flex-shrink: 0;
        }
        .srs-status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 0.42rem;
            vertical-align: middle;
        }
        .srs-sidebar-card {
            padding: 0.75rem 0.88rem;
            border-radius: 11px;
            border: 1px solid rgba(37, 99, 235, 0.18);
            background: var(--secondary-background-color);
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            font-size: 0.8rem;
            line-height: 1.65;
        }
        .srs-readiness-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
            padding: 0.18rem 0;
        }
        .srs-readiness-row + .srs-readiness-row {
            border-top: 1px solid rgba(100, 116, 139, 0.14);
        }

        /* --- Footer Disclaimer --- */
        .srs-disclaimer {
            margin-top: 1.75rem;
            padding: 0.85rem 1.05rem;
            border-radius: 11px;
            border: 1px solid rgba(100, 116, 139, 0.22);
            border-left: 3.5px solid #6366F1;
            background: var(--secondary-background-color);
            color: var(--text-color);
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            font-size: 0.8rem;
            line-height: 1.48;
            opacity: 0.9;
        }

        /* --- Stable Live Monitoring Image, KPI Grid & Compact Class Table --- */
        [data-testid="stImage"],
        [data-testid="stImage"] img,
        .srs-counts-table,
        .srs-counts-table *,
        .srs-kpi-grid,
        .srs-kpi-grid *,
        .srs-risk-banner,
        .srs-risk-banner * {
            opacity: 1 !important;
            transition: none !important;
        }
        .srs-kpi-grid .srs-card:hover {
            transform: none;
        }
        .srs-counts-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.86rem;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid rgba(100, 116, 139, 0.22);
            background: var(--secondary-background-color);
            color: var(--text-color);
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.045);
            margin-top: 0.35rem;
        }
        .srs-counts-table th,
        .srs-counts-table td {
            padding: 0.52rem 0.72rem;
            text-align: left;
            border-bottom: 1px solid rgba(100, 116, 139, 0.14);
        }
        .srs-counts-table th {
            background: rgba(37, 99, 235, 0.07);
            font-size: 0.73rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.045em;
            opacity: 0.86;
        }
        .srs-counts-table tbody tr:hover {
            background: rgba(37, 99, 235, 0.035);
        }
        .srs-counts-table tr:last-child td {
            border-bottom: none;
        }
        .srs-counts-num {
            text-align: right;
            font-variant-numeric: tabular-nums;
            font-weight: 700;
        }

        /* --- Consistent Page Header Across All Four Sections --- */
        .srs-page-header {
            display: flex;
            align-items: center;
            gap: 0.78rem;
            margin: 0.15rem 0 0.5rem 0;
        }
        .srs-page-icon {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            flex-shrink: 0;
            background: linear-gradient(135deg, #2563EB, #6366F1);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.28);
        }
        .srs-page-title {
            font-size: 1.38rem;
            font-weight: 750;
            letter-spacing: -0.02em;
            line-height: 1.2;
            color: var(--text-color);
        }
        .srs-page-subtitle {
            font-size: 0.86rem;
            opacity: 0.76;
            margin-top: 0.12rem;
            color: var(--text-color);
        }

        /* --- Responsive Adjustments (Small Laptops, Tablets & Mobile) --- */
        @media (max-width: 1120px) {
            .block-container {
                padding-left: 1.15rem;
                padding-right: 1.15rem;
            }
            .srs-kpi-grid {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
        }
        @media (max-width: 768px) {
            .block-container {
                padding-top: 0.85rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            .srs-hero {
                padding: 0.95rem 1rem;
            }
            .srs-hero h1 {
                font-size: 1.28rem;
            }
            .srs-card {
                padding: 0.82rem 0.92rem;
            }
            .srs-kpi-card {
                min-height: 98px;
            }
            .srs-kpi-value {
                font-size: 1.22rem;
            }
            .srs-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def badge_html(badge_key: str, custom_label: str = "") -> str:
    """Return inline HTML for an honest source badge readable in Light & Dark modes."""
    style = BADGE_STYLES.get(badge_key, BADGE_STYLES[BADGE_PLACEHOLDER])
    label = html.escape(custom_label or style["label"])
    return (
        f'<span class="srs-pill" style="color:{style["color"]};'
        f'background:{style["bg"]};border:1px solid {style["border"]};">'
        f"{label}</span>"
    )


def render_page_header(title: str, subtitle: str, icon: str = "shield") -> None:
    """Render a consistent modern icon-chip page header across all four sections."""
    st.markdown(
        f'<div class="srs-page-header">'
        f'<div class="srs-page-icon">{icon_svg(icon, 21)}</div>'
        f'<div>'
        f'<div class="srs-page-title">{html.escape(title)}</div>'
        f'<div class="srs-page-subtitle">{html.escape(subtitle)}</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, stage_label: str) -> None:
    """Render the clean, elevated top SaaS header."""
    st.markdown(
        f"""
        <div class="srs-hero">
            <div>
                <h1>{html.escape(title)}</h1>
                <p>{html.escape(subtitle)}</p>
            </div>
            <span class="srs-pill srs-stage-pill">{html.escape(stage_label)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card_html(
    label: str,
    value: str,
    subtitle: str,
    badge_key: str = "",
    *,
    accent: str = "blue",
    icon: str = "",
) -> str:
    """Build HTML for a single restrained, color-accented KPI card."""
    acc = KPI_ACCENTS.get(accent, KPI_ACCENTS["blue"])
    badge = f'<div style="margin-top:0.45rem;">{badge_html(badge_key)}</div>' if badge_key else ""
    svg = icon_svg(icon, size=15)
    icon_chip = (
        f'<span class="srs-kpi-icon" style="color:{acc["color"]};'
        f'background:{acc["icon_bg"]};border:1px solid {acc["border"]};">{svg}</span>'
        if svg
        else ""
    )
    style = (
        f'background:linear-gradient(135deg,{acc["bg"]} 0%,var(--secondary-background-color) 68%);'
        f'border-color:{acc["border"]};'
        f'border-top:3px solid {acc["color"]};'
    )
    return (
        f'<div class="srs-card srs-kpi-card" style="{style}">'
        f'<div>'
        f'<div class="srs-kpi-top">'
        f'<span class="srs-kpi-label">{html.escape(str(label))}</span>'
        f'{icon_chip}'
        f'</div>'
        f'<div class="srs-kpi-value">{html.escape(str(value))}</div>'
        f'</div>'
        f'<div>'
        f'<div class="srs-kpi-sub">{html.escape(str(subtitle))}</div>'
        f'{badge}'
        f'</div>'
        f'</div>'
    )


def build_kpi_grid_html(items: Sequence[dict], compact: bool = False) -> str:
    """Render multiple accented KPI cards inside a single zero-flicker CSS grid."""
    grid_cls = "srs-kpi-grid srs-kpi-grid-compact" if compact else "srs-kpi-grid"
    cards = "".join(
        kpi_card_html(
            label=item["label"],
            value=str(item["value"]),
            subtitle=item.get("subtitle", ""),
            badge_key=item.get("badge_key", ""),
            accent=item.get("accent", "blue"),
            icon=item.get("icon", ""),
        )
        for item in items
    )
    return f'<div class="{grid_cls}">{cards}</div>'


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str,
    badge_key: str = "",
    *,
    accent: str = "blue",
    icon: str = "",
) -> None:
    """Render a compact, theme-aware, color-accented KPI card."""
    st.markdown(
        kpi_card_html(
            label=label,
            value=value,
            subtitle=subtitle,
            badge_key=badge_key,
            accent=accent,
            icon=icon,
        ),
        unsafe_allow_html=True,
    )


def render_placeholder_panel(
    title: str,
    stage_label: str,
    description: str,
    planned_items: Iterable[str],
    badge_key: str = BADGE_PLACEHOLDER,
) -> None:
    """Render a consistent module status card for active or upcoming features."""
    items_html = "".join(f"<li>{item}</li>" for item in planned_items)
    accent_color = "#2563EB" if badge_key != BADGE_PLACEHOLDER else "#64748B"
    st.markdown(
        f"""
        <div class="srs-card" style="border-left:3.5px solid {accent_color};">
            <div style="display:flex;justify-content:space-between;align-items:center;
                flex-wrap:wrap;gap:0.45rem;margin-bottom:0.4rem;">
                <strong style="font-size:0.98rem;">{html.escape(title)}</strong>
                {badge_html(badge_key, f"{stage_label}")}
            </div>
            <p style="font-size:0.87rem;opacity:0.86;margin:0 0 0.45rem 0;line-height:1.45;">{description}</p>
            <ul style="font-size:0.83rem;opacity:0.82;margin:0;padding-left:1.2rem;line-height:1.45;">
                {items_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_warning_light(status: str, note: str = "") -> None:
    """Render a virtual roadside warning signal light (Safe / Caution / Danger)."""
    meta = RISK_META.get(status, RISK_META[RISK_SAFE])
    red_bg = "#ef4444" if status == RISK_DANGER else "#3f1d1d"
    amber_bg = "#f59e0b" if status == RISK_CAUTION else "#3b2f13"
    green_bg = "#22c55e" if status == RISK_SAFE else "#133320"
    red_glow = "box-shadow:0 0 12px rgba(239,68,68,0.65);" if status == RISK_DANGER else ""
    amber_glow = "box-shadow:0 0 12px rgba(245,158,11,0.6);" if status == RISK_CAUTION else ""
    green_glow = "box-shadow:0 0 12px rgba(34,197,94,0.55);" if status == RISK_SAFE else ""

    subtext = note or meta["summary"]
    st.markdown(
        f"""
        <div class="srs-signal-wrap" style="background:linear-gradient(135deg,{meta["bg"]},var(--secondary-background-color) 78%);border:1px solid {meta["border"]};">
            <div class="srs-signal-box">
                <div class="srs-lamp" style="background:{red_bg};{red_glow}"></div>
                <div class="srs-lamp" style="background:{amber_bg};{amber_glow}"></div>
                <div class="srs-lamp" style="background:{green_bg};{green_glow}"></div>
            </div>
            <div style="flex:1;min-width:190px;">
                <div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;
                    letter-spacing:0.06em;opacity:0.76;">
                    Virtual Roadside Warning Signal
                </div>
                <div style="font-size:1.5rem;font-weight:800;color:{meta["color"]};margin:0.15rem 0;">
                    {html.escape(status)}
                </div>
                <div style="font-size:0.87rem;opacity:0.9;line-height:1.42;">{html.escape(subtext)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer_disclaimer() -> None:
    """Display the prototype safety disclaimer at the bottom of every page."""
    st.markdown(
        f'<div class="srs-disclaimer">{DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )
