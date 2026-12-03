import io
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# ==============================================================================
# 1. KONFIGURASI HALAMAN & GAYA VISUAL (DARK ACADEMIA + ANIMASI DEMO LAYAR)
# ==============================================================================
st.set_page_config(
    page_title="Laboratorium Klasifikasi Material Berdasarkan Sifat Fisis",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700;800&family=Lora:ital,wght@0,500;0,600;0,700;1,500&display=swap');

    :root {
        --primary-color: #7C2D12 !important;
        --background-color: #1F1A17 !important;
        --secondary-background-color: #F4ECE1 !important;
        --text-color: #2B2118 !important;
    }

    header[data-testid="stHeader"], footer {
        display: none !important;
    }

    @keyframes fadeSlideUp {
        0% { opacity: 0; transform: translateY(18px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    /* Transisi Pergantian Berkas Kiri <-> Kanan */
    @keyframes slideFromRight {
        0% { opacity: 0; transform: translateX(46px); }
        100% { opacity: 1; transform: translateX(0px); }
    }
    @keyframes slideFromLeft {
        0% { opacity: 0; transform: translateX(-46px); }
        100% { opacity: 1; transform: translateX(0px); }
    }

    /* Animasi Kursor Penunjuk Interaktif (Bergerak -> Klik -> Pindah -> Klik) */
    @keyframes demoPointer1 {
        0%, 100% { top: 24px; left: 18%; transform: scale(1); }
        25% { top: 24px; left: 18%; transform: scale(0.82); }
        55% { top: 24px; left: 56%; transform: scale(1); }
        75% { top: 24px; left: 56%; transform: scale(0.82); }
    }
    @keyframes demoPointer3 {
        0%, 100% { top: 18px; left: 22%; transform: scale(1); }
        22% { top: 18px; left: 22%; transform: scale(0.8); }
        55% { top: 72px; left: 44%; transform: scale(1); }
        80% { top: 72px; left: 68%; transform: scale(0.95); }
    }

    /* Animasi Reaksi Layar Simulasi */
    @keyframes btnPressFlash {
        0%, 18%, 100% { background: #E7DAC6; color: #2B2118; transform: scale(1); }
        24%, 65% { background: #7C2D12; color: #F9F2E7; transform: scale(0.96); box-shadow: 0 0 12px rgba(212,175,55,0.65); }
    }
    @keyframes typingWidth {
        0%, 12% { width: 0ch; }
        45%, 88% { width: 11ch; }
        100% { width: 0ch; }
    }
    @keyframes sliderSyncA {
        0%, 22%, 100% { width: 22%; }
        45%, 85% { width: 84%; }
    }
    @keyframes sliderSyncB {
        0%, 22%, 100% { width: 35%; }
        45%, 85% { width: 72%; }
    }
    @keyframes resultReveal {
        0%, 38%, 100% { opacity: 0.45; transform: scale(0.98); border-color: #8C6D46; }
        48%, 88% { opacity: 1; transform: scale(1); border-color: #D4AF37; }
    }
    @keyframes scanLaser {
        0%, 100% { top: 8%; }
        50% { top: 86%; }
    }
    @keyframes barGrow1 {
        0%, 20%, 100% { height: 22%; }
        50%, 88% { height: 86%; }
    }
    @keyframes barGrow2 {
        0%, 20%, 100% { height: 30%; }
        50%, 88% { height: 64%; }
    }
    @keyframes floatBlock {
        0%, 15%, 100% { top: 56%; }
        52%, 88% { top: 24%; }
    }
    @keyframes rotateAtom {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }

    html, body, [class*="css"], .stApp, p, span, div, label, input, select, textarea, th, td, button {
        font-family: 'Lora', Georgia, serif !important;
        font-weight: 600 !important;
        font-synthesis: none !important;
    }

    /* Latar Belakang Luar Gelap (Arsip Klasik) */
    .stApp {
        background-color: #1F1A17 !important;
        background-image:
            radial-gradient(circle at 20% 20%, rgba(120, 85, 58, 0.16) 0%, transparent 50%),
            radial-gradient(circle at 80% 75%, rgba(92, 64, 43, 0.18) 0%, transparent 55%),
            repeating-linear-gradient(45deg, rgba(255, 248, 231, 0.015) 0px, rgba(255, 248, 231, 0.015) 2px, transparent 2px, transparent 8px);
    }

    /* KOTAK KONTEN UTAMA PERKAMEN TERANG */
    .block-container {
        max-width: 1240px !important;
        margin-top: 1.4rem !important;
        margin-bottom: 2.5rem !important;
        padding: 2rem 2.2rem 2.6rem 2.2rem !important;
        background-color: #F4ECE1 !important;
        background-image: linear-gradient(180deg, #F8F2E9 0%, #EFE4D4 100%) !important;
        border: 2.5px solid #8C6D46 !important;
        border-radius: 8px !important;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.65) !important;
    }

    /* Teks Gelap di Dalam Kertas Perkamen */
    .block-container p:not(.hero-wrapper *):not(.demo-window *),
    .block-container span:not(.hero-wrapper *):not(.demo-window *):not([data-baseweb="tag"] *):not(button[kind="primary"] *),
    .block-container li:not(.hero-wrapper *):not(.demo-window *),
    .block-container label,
    .block-container div:not(.hero-wrapper):not(.hero-wrapper *):not(.demo-window):not(.demo-window *),
    .block-container h1:not(.hero-wrapper *),
    .block-container h2:not(.hero-wrapper *),
    .block-container h3:not(.hero-wrapper *) {
        color: #2B2118 !important;
    }

    /* Kotak Sub-Container di Dalam Halaman */
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stForm"] {
        background-color: #FAF5EC !important;
        border: 1.5px solid #B68F54 !important;
        border-radius: 6px !important;
        padding: 1.25rem 1.35rem !important;
        box-shadow: 0 4px 14px rgba(43, 33, 24, 0.08) !important;
    }

    /* Tab Navigasi Sub-Menu */
    button[data-baseweb="tab"] {
        font-family: 'Cinzel', serif !important;
        font-weight: 700 !important;
        color: #5C4632 !important;
        background-color: #EAE0D0 !important;
        border: 1px solid #B68F54 !important;
        border-bottom: none !important;
        border-radius: 5px 5px 0 0 !important;
        padding: 0.55rem 1.1rem !important;
        margin-right: 0.35rem !important;
    }
    button[data-baseweb="tab"] p,
    button[data-baseweb="tab"] span {
        color: inherit !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #7C2D12 !important;
        color: #F9F2E7 !important;
        border-color: #7C2D12 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p,
    button[data-baseweb="tab"][aria-selected="true"] span {
        color: #F9F2E7 !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #7C2D12 !important;
    }
    div[data-baseweb="tab-panel"] {
        background-color: #FAF5EC !important;
        border: 1.5px solid #8C6D46 !important;
        border-radius: 0 6px 6px 6px !important;
        padding: 1.35rem !important;
    }

    /* Kotak Input & Dropdown */
    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        border: 1.5px solid #8C6D46 !important;
        border-radius: 4px !important;
        background-color: #FFFFFF !important;
        color: #2B2118 !important;
    }
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] div,
    div[data-baseweb="select"] span {
        color: #2B2118 !important;
    }
    span[data-baseweb="tag"] {
        background-color: #7C2D12 !important;
        color: #F9F2E7 !important;
        border: 1px solid #D4AF37 !important;
        border-radius: 3px !important;
    }
    span[data-baseweb="tag"] span,
    span[data-baseweb="tag"] svg {
        color: #F9F2E7 !important;
        fill: #F9F2E7 !important;
    }

    /* Alert, Link, & Slider */
    a, a:visited, a:hover {
        color: #7C2D12 !important;
    }
    div[data-testid="stAlert"] {
        background-color: #EFE2CE !important;
        border: 1.5px solid #8C6D46 !important;
        border-left: 5px solid #7C2D12 !important;
    }
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] svg {
        color: #2B2118 !important;
        fill: #7C2D12 !important;
    }
    div[data-baseweb="slider"] div[role="slider"] {
        background-color: #7C2D12 !important;
        border-color: #D4AF37 !important;
    }

    /* =========================================================================
       POP-UP TUTORIAL WALKTHROUGH INTERAKTIF (DARK ACADEMIA SCREEN DEMO)
       ========================================================================= */
    div[data-testid="stDialog"] div[role="dialog"] {
        background-color: #F3E9DA !important;
        background-image: linear-gradient(180deg, #F6EEE0 0%, #EADBC7 100%) !important;
        border: 2.5px solid #7C5C38 !important;
        outline: 1px solid rgba(124, 92, 56, 0.5);
        outline-offset: -7px;
        border-radius: 6px !important;
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.82) !important;
    }
    div[data-testid="stDialog"] p:not(.demo-window *),
    div[data-testid="stDialog"] li:not(.demo-window *),
    div[data-testid="stDialog"] h1,
    div[data-testid="stDialog"] h2,
    div[data-testid="stDialog"] h3,
    div[data-testid="stDialog"] span:not(.demo-window *):not(button[kind="primary"] *) {
        color: #2B2118 !important;
    }

    .slide-anim-next {
        animation: slideFromRight 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .slide-anim-prev {
        animation: slideFromLeft 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
    }

    /* Jendela Simulasi Layar Mini (Interactive Screen Mockup) */
    .demo-window {
        background: #231A13 !important;
        border: 2px solid #B68F54 !important;
        border-radius: 6px;
        margin: 0.45rem 0 0.85rem 0;
        overflow: hidden;
        box-shadow: 0 10px 26px rgba(24, 18, 13, 0.45);
    }
    .demo-topbar {
        background: #18110C !important;
        border-bottom: 1px solid #8C6D46 !important;
        padding: 0.42rem 0.85rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .demo-dots {
        display: flex;
        gap: 5px;
    }
    .demo-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #8C6D46 !important;
    }
    .demo-url {
        font-family: 'Cinzel', serif !important;
        font-size: 0.72rem;
        color: #F3E5AB !important;
        letter-spacing: 0.05em;
    }
    .demo-canvas {
        padding: 0.95rem 1.1rem;
        position: relative;
        min-height: 158px;
        background: radial-gradient(circle at 80% 20%, rgba(124, 45, 18, 0.25) 0%, transparent 60%), #261C15 !important;
    }

    /* Kursor Tangan/Panah Simulasi Tutorial */
    .sim-cursor {
        position: absolute;
        width: 18px;
        height: 18px;
        z-index: 20;
        pointer-events: none;
    }
    .sim-cursor-arrow {
        width: 0;
        height: 0;
        border-left: 8px solid transparent;
        border-right: 8px solid transparent;
        border-bottom: 16px solid #F3E5AB !important;
        transform: rotate(-28deg);
        filter: drop-shadow(0 2px 4px rgba(0,0,0,0.85));
    }
    .sim-cursor-ring {
        position: absolute;
        top: -5px;
        left: -4px;
        width: 22px;
        height: 22px;
        border: 2px solid #D4AF37 !important;
        border-radius: 50%;
        opacity: 0.75;
    }

    /* Elemen Simulasi di Dalam Layar Demo */
    .sim-row {
        display: flex;
        gap: 0.65rem;
        align-items: center;
        margin-bottom: 0.6rem;
    }
    .sim-pill-btn {
        background: #E7DAC6 !important;
        color: #2B2118 !important;
        border: 1.5px solid #B68F54 !important;
        border-radius: 4px;
        padding: 0.32rem 0.7rem;
        font-family: 'Cinzel', serif !important;
        font-size: 0.74rem;
    }
    .sim-pill-flash {
        border: 1.5px solid #D4AF37 !important;
        border-radius: 4px;
        padding: 0.32rem 0.7rem;
        font-family: 'Cinzel', serif !important;
        font-size: 0.74rem;
        animation: btnPressFlash 3.2s infinite ease-in-out;
    }
    .sim-input-box {
        background: #FAF5EC !important;
        color: #2B2118 !important;
        border: 1.5px solid #B68F54 !important;
        border-radius: 4px;
        padding: 0.32rem 0.65rem;
        font-size: 0.78rem;
        min-width: 195px;
        display: flex;
        align-items: center;
    }
    .sim-typing-text {
        display: inline-block;
        overflow: hidden;
        white-space: nowrap;
        border-right: 2px solid #7C2D12 !important;
        color: #2B2118 !important;
        font-family: 'Lora', serif !important;
        animation: typingWidth 3.6s steps(11, end) infinite;
    }
    .sim-card-panel {
        background: rgba(250, 245, 236, 0.09) !important;
        border: 1px solid #B68F54 !important;
        border-radius: 4px;
        padding: 0.55rem 0.75rem;
        color: #F3E5AB !important;
        font-size: 0.78rem;
        flex: 1;
    }
    .sim-slider-bg {
        background: rgba(243, 229, 171, 0.2) !important;
        height: 7px;
        border-radius: 4px;
        margin: 0.35rem 0;
        overflow: hidden;
    }
    .sim-slider-fill-1 {
        background: #D4AF37 !important;
        height: 100%;
        animation: sliderSyncA 3.2s infinite ease-in-out;
    }
    .sim-slider-fill-2 {
        background: #B68F54 !important;
        height: 100%;
        animation: sliderSyncB 3.2s infinite ease-in-out;
    }
    .sim-result-box {
        background: #7C2D12 !important;
        border: 2px solid #D4AF37 !important;
        border-radius: 5px;
        padding: 0.55rem 0.8rem;
        text-align: center;
        color: #F3E5AB !important;
        animation: resultReveal 3.2s infinite ease-in-out;
    }

    /* Kartu Instruksi Langkah */
    .dossier-note-card {
        background: #FAF4EA !important;
        border: 1.5px solid #8C6D46 !important;
        border-left: 5px solid #7C2D12 !important;
        border-radius: 4px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 3px 10px rgba(43, 33, 24, 0.08);
    }
    .clue-strip {
        background: #EAE0D0 !important;
        border: 1px dashed #8C6D46 !important;
        padding: 0.45rem 0.75rem;
        border-radius: 3px;
        margin: 0.45rem 0 0.65rem 0;
        font-size: 0.86rem;
    }

    /* Indikator Nomor Berkas Romawi di Atas */
    .dossier-index-bar {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 0.5rem;
        margin: 0.15rem 0 0.55rem 0;
    }
    .idx-pill {
        font-family: 'Cinzel', serif !important;
        font-size: 0.75rem;
        padding: 0.2rem 0.6rem;
        border-radius: 3px;
        background: #E5D7C3 !important;
        border: 1px solid #8C6D46 !important;
        color: #5C4632 !important;
    }
    .idx-pill-active {
        font-family: 'Cinzel', serif !important;
        font-size: 0.77rem;
        padding: 0.24rem 0.78rem;
        border-radius: 3px;
        background: #7C2D12 !important;
        border: 1.5px solid #D4AF37 !important;
        color: #F9F2E7 !important;
    }

    /* Banner Penyelidikan Aktif di Halaman Utama setelah Klik Praktik */
    .coach-banner {
        background: linear-gradient(90deg, #EFE2CE 0%, #FAF5EC 100%) !important;
        border: 1.5px solid #7C2D12 !important;
        border-left: 6px solid #7C2D12 !important;
        border-radius: 4px;
        padding: 0.82rem 1.1rem;
        margin-bottom: 1rem;
        animation: slideFromRight 0.45s ease-out both;
    }

    /* HERO BANNER GELAP DENGAN TEKS EMAS TERANG */
    .hero-wrapper {
        background: linear-gradient(135deg, #2A2018 0%, #3B2C20 55%, #231A13 100%) !important;
        border: 2px solid #B68F54 !important;
        outline: 1px solid rgba(182, 143, 84, 0.45);
        outline-offset: -7px;
        border-radius: 6px;
        padding: 2.3rem 2rem;
        text-align: center;
        margin-bottom: 1.1rem;
        box-shadow: 0 10px 26px rgba(43, 33, 24, 0.25);
        animation: fadeSlideUp 0.55s ease-out both;
    }
    .hero-pill {
        display: inline-block;
        background: #7C2D12 !important;
        border: 1px solid #D4AF37 !important;
        color: #F9F2E7 !important;
        font-family: 'Cinzel', serif !important;
        font-size: 0.82rem;
        padding: 0.38rem 1.15rem;
        border-radius: 3px;
        margin-bottom: 0.9rem;
    }
    .hero-title {
        font-family: 'Cinzel', Georgia, serif !important;
        font-size: clamp(1.95rem, 3.8vw, 2.9rem);
        font-weight: 800 !important;
        color: #F3E5AB !important;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.55);
        line-height: 1.2;
        margin-bottom: 0.75rem;
    }
    .hero-desc {
        font-size: 1rem;
        color: #E6D7C3 !important;
        max-width: 780px;
        margin: 0 auto 1.2rem auto;
        line-height: 1.6;
    }
    .hero-tags {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 0.6rem;
    }
    .hero-tag-item {
        background: rgba(244, 236, 225, 0.12) !important;
        border: 1px dashed #B68F54 !important;
        color: #F3E5AB !important;
        font-size: 0.83rem;
        padding: 0.34rem 0.9rem;
        border-radius: 3px;
    }
    .hero-sub-label {
        font-size: 0.93rem;
        color: #E6D7C3 !important;
    }
    .hero-result-title {
        font-family: 'Cinzel', serif !important;
        font-size: 2rem;
        font-weight: 800 !important;
        color: #F3E5AB !important;
        margin: 0.15rem 0;
    }
    .hero-result-sub {
        font-size: 0.9rem;
        color: #F9F2E7 !important;
    }
    .hero-result-sub b {
        color: #F3E5AB !important;
    }

    /* Semua Tombol */
    .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
        border-radius: 4px !important;
        padding: 0.6rem 0.75rem !important;
        font-family: 'Cinzel', serif !important;
        font-size: 0.84rem !important;
        border: 1.5px solid #8C6D46 !important;
        background-color: #EAE0D0 !important;
        color: #2B2118 !important;
        transition: transform 0.18s ease, background-color 0.18s ease !important;
    }
    .stButton > button p, .stButton > button span,
    .stDownloadButton > button p, .stDownloadButton > button span,
    .stFormSubmitButton > button p, .stFormSubmitButton > button span {
        color: #2B2118 !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
        background-color: #DFD1BC !important;
        border-color: #7C2D12 !important;
        transform: translateY(-2px);
    }
    .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6E2310 0%, #8F3219 100%) !important;
        color: #F9F2E7 !important;
        border: 1.5px solid #D4AF37 !important;
    }
    .stButton > button[kind="primary"] p,
    .stButton > button[kind="primary"] span,
    .stFormSubmitButton > button[kind="primary"] p,
    .stFormSubmitButton > button[kind="primary"] span {
        color: #F9F2E7 !important;
    }

    /* Kartu & Header Bagian */
    .section-box {
        background: #EAE0D0 !important;
        border: 1.5px solid #8C6D46 !important;
        border-left: 6px solid #7C2D12 !important;
        border-radius: 4px;
        padding: 0.95rem 1.3rem;
        margin: 1.1rem 0 0.9rem 0;
        animation: fadeSlideUp 0.6s ease-out both;
    }
    .section-box-title {
        font-family: 'Cinzel', serif !important;
        font-size: 1.2rem;
        font-weight: 800 !important;
        color: #2B2118 !important;
    }
    .section-box-sub {
        font-size: 0.92rem;
        color: #5C4632 !important;
        margin-top: 0.2rem;
    }
    .blue-card, .cat-card {
        background: #FAF5EC !important;
        border: 1.5px solid #8C6D46 !important;
        border-radius: 5px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 0.95rem;
        box-shadow: 0 3px 10px rgba(43, 33, 24, 0.06);
        animation: fadeSlideUp 0.7s ease-out both;
    }
    .compare-card {
        background: linear-gradient(180deg, #EFE2CE 0%, #FAF5EC 100%) !important;
        border: 1.5px solid #8C6D46 !important;
        border-top: 4px solid #7C2D12 !important;
        border-radius: 4px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 0.8rem;
    }
    .kpi-label {
        font-family: 'Cinzel', serif !important;
        font-size: 0.78rem;
        color: #5C4632 !important;
        text-transform: uppercase;
    }
    .kpi-num {
        font-family: 'Cinzel', serif !important;
        font-size: 1.85rem;
        font-weight: 800 !important;
        color: #7C2D12 !important;
        margin: 0.2rem 0;
    }
    .kpi-sub { font-size: 0.87rem; color: #5C4632 !important; }
    .cat-title {
        font-family: 'Cinzel', serif !important;
        font-size: 1.08rem;
        font-weight: 800 !important;
        color: #3E2723 !important;
        margin-bottom: 0.4rem;
    }
    .cat-body { font-size: 0.92rem; color: #2B2118 !important; line-height: 1.6; }
    .info-banner {
        background: #EFE2CE !important;
        border: 1px solid #8C6D46 !important;
        border-left: 5px solid #7C2D12 !important;
        padding: 0.95rem 1.2rem;
        border-radius: 4px;
        color: #2B2118 !important;
        margin-bottom: 1.1rem;
    }
    div[data-testid="stMetricValue"] { font-family: 'Cinzel', serif !important; color: #7C2D12 !important; }
    div[data-testid="stMetricLabel"] { color: #5C4632 !important; }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. BERKAS PANDUAN DETEKTIF DENGAN SIMULASI GERAKAN LAYAR (6 TAHAP)
# ==============================================================================
ROMAN_NUMERALS = ["I", "II", "III", "IV", "V", "VI"]

TUTORIAL_STEPS = [
    {
        "step_num": 1,
        "roman": "I",
        "target_menu": "Beranda",
        "judul": "Berkas I — Perbandingan Spesimen & Pemutaran Kisi 3D",
        "aksi_tombol": "Klik Tab [Beranda] ❯ Pilih Material (A) & Material (B) ❯ Geser Model Kisi 3D",
        "instruksi": [
            "1. Di bilah menu utama, klik tombol <b>Beranda</b>.",
            "2. Buka kotak <b>Perbandingan Cepat Antar Material</b>, lalu klik dropdown <i>Material Pertama (A)</i> dan <i>Material Kedua (B)</i> untuk melihat selisih sifat fisisnya.",
            "3. Arahkan kursor ke kotak <b>Visualisasi Struktur 3D</b> lalu seret ke kiri/kanan untuk memutar kisi atom."
        ],
        "panggung_html": """
        <div class="demo-window">
            <div class="demo-topbar">
                <div class="demo-dots"><span class="demo-dot"></span><span class="demo-dot"></span><span class="demo-dot"></span></div>
                <div class="demo-url">PERAGA LAYAR I • MENU BERANDA</div>
</div>
            <div class="demo-canvas">
                <div class="sim-cursor" style="animation: demoPointer1 3.4s infinite ease-in-out;">
                    <div class="sim-cursor-ring"></div><div class="sim-cursor-arrow"></div>
                </div>
                <div class="sim-row">
                    <span class="sim-pill-flash">Spesimen A: Baja Karbon</span>
                    <span class="sim-pill-flash" style="animation-delay:1.2s;">Spesimen B: Polietilena</span>
                </div>
                <div class="sim-row">
                    <div class="sim-card-panel">
                        <b>Hasil Komparasi:</b><br>
                        Lebih ringan: Polietilena (0.95 g/cm³)<br>
                        Lebih tahan panas: Baja Karbon (1450 °C)
                    </div>
                    <div class="sim-card-panel" style="text-align:center; max-width:145px;">
                        <div style="width:36px; height:36px; margin:2px auto; border:2px dashed #D4AF37; border-radius:50%; animation: rotateAtom 5s linear infinite;"></div>
                        <span style="font-size:0.72rem; color:#F3E5AB;">Kisi Atom 3D</span>
                    </div>
                </div>
            </div>
        </div>
        """
    },
    {
        "step_num": 2,
        "roman": "II",
        "target_menu": "Data Material",
        "judul": "Berkas II — Pencarian 200 Spesimen & Unduh Berkas Excel",
        "aksi_tombol": "Klik Tab [Data Material] ❯ Ketik Nama di Kotak Cari ❯ Klik [Unduh Template Excel]",
        "instruksi": [
            "1. Klik tombol <b>Data Material</b> di bilah navigasi atas.",
            "2. Klik kotak <b>Cari nama material</b> lalu ketik nama bahan (misal: <i>Aluminium</i>) untuk menyaring tabel 200 spesimen.",
            "3. Klik tombol <b>Unduh CSV</b> atau <b>Unduh Template Excel (.xlsx)</b>, atau pilih tab <b>Unggah Excel / CSV Sendiri</b> untuk memakai data praktikum Anda."
        ],
        "panggung_html": """
        <div class="demo-window">
            <div class="demo-topbar">
                <div class="demo-dots"><span class="demo-dot"></span><span class="demo-dot"></span><span class="demo-dot"></span></div>
                <div class="demo-url">PERAGA LAYAR II • DATABASE 200 SPESIMEN</div>
            </div>
            <div class="demo-canvas">
                <div class="sim-row">
                    <div class="sim-input-box">Cari: <span class="sim-typing-text">Aluminium</span></div>
                    <span class="sim-pill-flash" style="animation-delay:1.4s;">Unduh Excel (.xlsx)</span>
                </div>
                <div class="sim-card-panel" style="font-size:0.75rem;">
                    MAT-002 | <b>Aluminium 6061</b> | Logam | 2.70 g/cm³ | 650 °C<br>
                    MAT-022 | <b>Aluminium 6061 #022</b> | Logam | 2.68 g/cm³ | 648 °C
                </div>
            </div>
        </div>
        """
    },
    {
        "step_num": 3,
        "roman": "III",
        "target_menu": "Klasifikasi",
        "judul": "Berkas III — Klik Preset Laboratorium & Geser 6 Tuas Fisis",
        "aksi_tombol": "Klik [Klasifikasi] ❯ Tekan Tombol [Tembaga Murni] ❯ Geser 6 Tuas Parameter Fisis",
        "instruksi": [
            "1. Klik tombol <b>Klasifikasi</b> pada bilah navigasi utama.",
            "2. Tekan salah satu tombol <b>Preset Laboratorium</b> (misal: <i>Tembaga Murni</i>) untuk mengisi angka fisis otomatis, atau geser ke-6 slider parameter fisis secara manual.",
            "3. Amati kartu hasil di sebelah kanan yang menampilkan <b>Golongan Material Terdeteksi</b>, tingkat keyakinan AI, dan 3 spesimen termirip."
        ],
        "panggung_html": """
        <div class="demo-window">
            <div class="demo-topbar">
                <div class="demo-dots"><span class="demo-dot"></span><span class="demo-dot"></span><span class="demo-dot"></span></div>
                <div class="demo-url">PERAGA LAYAR III • KLASIFIKASI OTOMATIS AI</div>
            </div>
            <div class="demo-canvas">
                <div class="sim-cursor" style="animation: demoPointer3 3.2s infinite ease-in-out;">
                    <div class="sim-cursor-ring"></div><div class="sim-cursor-arrow"></div>
                </div>
                <div class="sim-row">
                    <span class="sim-pill-flash">Preset: Tembaga Murni</span>
                    <span class="sim-pill-btn">Serat Karbon</span>
                    <span class="sim-pill-btn">Tungsten</span>
                </div>
                <div class="sim-row">
                    <div class="sim-card-panel">
                        Densitas: 8.95 g/cm³<div class="sim-slider-bg"><div class="sim-slider-fill-1"></div></div>
                        Konduktivitas Termal: 398 W/m·K<div class="sim-slider-bg"><div class="sim-slider-fill-2"></div></div>
                    </div>
                    <div class="sim-result-box" style="min-width:155px;">
                        <div style="font-size:0.68rem;">HASIL DETEKSI</div>
                        <div style="font-family:'Cinzel',serif; font-size:1.1rem; font-weight:800;">LOGAM</div>
                        <div style="font-size:0.7rem;">Keyakinan: 99.4%</div>
                    </div>
                </div>
            </div>
        </div>
        """
    },
    {
        "step_num": 4,
        "roman": "IV",
        "target_menu": "Visual & Kamera",
        "judul": "Berkas IV — Pemindaian Permukaan Sampel Lewat Kamera / Foto",
        "aksi_tombol": "Klik [Visual & Kamera] ❯ Pilih [Kamera Webcam] atau [Unggah Foto] ❯ Lihat Analisis RGB",
        "instruksi": [
            "1. Klik tombol <b>Visual & Kamera</b> pada bilah navigasi.",
            "2. Pilih <b>Kamera Webcam Langsung</b> lalu tekan <i>Take Photo</i>, atau pilih <b>Unggah Foto Sampel</b> untuk memilih gambar permukaan material.",
            "3. Perhatikan pembacaan <b>Kecerahan Permukaan</b>, <b>Indeks Kilap Pantulan</b>, dan diagram batang komposisi warna RGB."
        ],
        "panggung_html": """
        <div class="demo-window">
            <div class="demo-topbar">
                <div class="demo-dots"><span class="demo-dot"></span><span class="demo-dot"></span><span class="demo-dot"></span></div>
                <div class="demo-url">PERAGA LAYAR IV • PEMINDAIAN OPTIK SAMPEL</div>
            </div>
            <div class="demo-canvas">
                <div class="sim-row">
                    <div class="sim-card-panel" style="position:relative; height:96px; max-width:165px; text-align:center; overflow:hidden;">
                        <div style="position:absolute; left:6%; right:6%; height:2px; background:#D4AF37; box-shadow:0 0 8px #D4AF37; animation: scanLaser 2.6s infinite ease-in-out;"></div>
                        <div style="margin-top:26px; font-size:0.74rem;">Jendela Sampel<br><b>Kilap: 0.78</b></div>
                    </div>
                    <div class="sim-card-panel" style="height:96px; display:flex; align-items:flex-end; gap:10px; padding-bottom:10px;">
                        <div style="flex:1; background:#7C2D12; border:1px solid #D4AF37; animation: barGrow1 3s infinite;"></div>
                        <div style="flex:1; background:#8C6D46; border:1px solid #D4AF37; animation: barGrow2 3s infinite;"></div>
                        <div style="flex:1; background:#D4AF37; border:1px solid #F3E5AB; animation: barGrow1 3s infinite 0.4s;"></div>
                        <div style="font-size:0.74rem; align-self:center;">Estimasi:<br><b>Logam / Magnetik</b></div>
                    </div>
                </div>
            </div>
        </div>
        """
    },
    {
        "step_num": 5,
        "roman": "V",
        "target_menu": "Simulasi & Grafik",
        "judul": "Berkas V — Eksperimen Fisika Interaktif (Archimedes, Listrik, Hooke)",
        "aksi_tombol": "Klik [Simulasi & Grafik] ❯ Pilih Tab Eksperimen ❯ Geser Tuas Volume / Tegangan / Gaya",
        "instruksi": [
            "1. Klik tombol <b>Simulasi & Grafik</b> pada bilah navigasi utama.",
            "2. Pilih salah satu tab eksperimen: <b>Uji Daya Apung (Archimedes)</b>, <b>Uji Rangkaian Listrik</b>, <b>Uji Tarik (Hukum Hooke)</b>, <b>Perbandingan & Radar</b>, atau <b>Konduksi Panas</b>.",
            "3. Geser tuas variabel uji untuk mengamati posisi benda di dalam bejana cairan, nyala lampu rangkaian DC, atau regangan batang."
        ],
        "panggung_html": """
        <div class="demo-window">
            <div class="demo-topbar">
                <div class="demo-dots"><span class="demo-dot"></span><span class="demo-dot"></span><span class="demo-dot"></span></div>
                <div class="demo-url">PERAGA LAYAR V • SIMULASI BEJANA ARCHIMEDES</div>
            </div>
            <div class="demo-canvas">
                <div class="sim-row">
                    <div class="sim-card-panel">
                        Material: <b>HDPE (0.95 g/cm³)</b><br>
                        Cairan: <b>Air Murni (1.00 g/cm³)</b>
                        <div class="sim-slider-bg"><div class="sim-slider-fill-1"></div></div>
                        Status: <b>TERAPUNG (Fa = W)</b>
                    </div>
                    <div class="sim-card-panel" style="position:relative; height:98px; max-width:155px; overflow:hidden;">
                        <div style="position:absolute; bottom:0; left:0; right:0; height:58%; background:rgba(182,143,84,0.35); border-top:1.5px solid #D4AF37;"></div>
                        <div style="position:absolute; left:32%; width:36%; height:26px; background:#7C2D12; border:1.5px solid #F3E5AB; animation: floatBlock 3.2s infinite ease-in-out;"></div>
                    </div>
                </div>
            </div>
        </div>
        """
    },
    {
        "step_num": 6,
        "roman": "VI",
        "target_menu": "Panduan & About Us",
        "judul": "Berkas VI — Metodologi Ilmiah, Evaluasi Model, Galeri Foto & Kuis",
        "aksi_tombol": "Klik [Panduan & About Us] ❯ Buka Tab Metodologi, Evaluasi Model, Foto & ATH-Bot",
        "instruksi": [
            "1. Klik tombol paling kanan <b>Panduan & About Us</b> pada bilah navigasi.",
            "2. Buka tab <b>1. Gambaran Proyek, Data & Teori</b> dan <b>2. Konfigurasi, Pelatihan & Evaluasi Model</b> untuk meninjau akurasi model serta Confusion Matrix.",
            "3. Buka tab <b>3. Dokumentasi Foto & Screenshot</b> untuk melihat bukti pengembangan, atau uji wawasan pada tab <b>Kuis</b> & <b>Tanya ATH-Bot</b>."
        ],
        "panggung_html": """
        <div class="demo-window">
            <div class="demo-topbar">
                <div class="demo-dots"><span class="demo-dot"></span><span class="demo-dot"></span><span class="demo-dot"></span></div>
                <div class="demo-url">PERAGA LAYAR VI • EVALUASI MODEL & DOKUMENTASI</div>
            </div>
            <div class="demo-canvas">
                <div class="sim-row">
                    <span class="sim-pill-btn">1. Teori & Data</span>
                    <span class="sim-pill-flash">2. Evaluasi Model</span>
                    <span class="sim-pill-btn">3. Galeri Foto</span>
                </div>
                <div class="sim-row">
                    <div class="sim-card-panel">
                        Akurasi Random Forest:<div class="sim-slider-bg"><div class="sim-slider-fill-1"></div></div>
                        Akurasi KNN (k=5):<div class="sim-slider-bg"><div class="sim-slider-fill-2"></div></div>
                    </div>
                    <div class="sim-result-box" style="min-width:155px;">
                        <div style="font-size:0.68rem;">SPLIT UJI 80:20</div>
                        <div style="font-family:'Cinzel',serif; font-size:1.05rem; font-weight:800;">160 / 40</div>
                        <div style="font-size:0.7rem;">Confusion Matrix Siap</div>
                    </div>
                </div>
            </div>
        </div>
        """
    }
]

if "tut_step_idx" not in st.session_state:
    st.session_state.tut_step_idx = 0
if "tut_dir" not in st.session_state:
    st.session_state.tut_dir = "next"
if "coach_tip_text" not in st.session_state:
    st.session_state.coach_tip_text = ""

@st.dialog("Panduan Interaktif Penggunaan Laboratorium (Tahap I – VI)", width="large")
def tampilkan_popup_tutorial():
    idx = st.session_state.tut_step_idx
    total = len(TUTORIAL_STEPS)
    step = TUTORIAL_STEPS[idx]
    anim_cls = "slide-anim-next" if st.session_state.tut_dir == "next" else "slide-anim-prev"

    # Bilah Indeks Angka Romawi I - VI
    idx_html = '<div class="dossier-index-bar">'
    for i_d in range(total):
        cls_d = "idx-pill-active" if i_d == idx else "idx-pill"
        label_d = f"Tahap {ROMAN_NUMERALS[i_d]}" if i_d == idx else ROMAN_NUMERALS[i_d]
        idx_html += f'<span class="{cls_d}">{label_d}</span>'
    idx_html += "</div>"
    st.markdown(idx_html, unsafe_allow_html=True)

    # Konten Geser Kiri-Kanan (Jendela Animasi Demo Layar + Kartu Catatan)
    instruksi_li = "".join([f"<li style='margin-bottom:0.38rem;'>{item}</li>" for item in step["instruksi"]])
    step["panggung_html"] = "".join(line.strip() for line in step["panggung_html"].strip().splitlines())
    st.markdown(f"""
<div class="{anim_cls}">
{step['panggung_html']}
<div class="dossier-note-card">
<div class="cat-title" style="font-size:1.12rem;">{step['judul']}</div>
<div class="clue-strip">
<b>Urutan Klik Tombol:</b> {step['aksi_tombol']}
            </div>
<ul style="margin:0; padding-left:1.25rem; font-size:0.92rem; line-height:1.58;">
{instruksi_li}
</ul>
</div>
</div>
    """, unsafe_allow_html=True)

    # Navigasi Geser Kiri (Sebelumnya) & Geser Kanan (Berikutnya)
    c_prev, c_try, c_next = st.columns([1, 1.45, 1])
    with c_prev:
        if idx > 0:
            if st.button("❮ Sebelumnya", key="tut_prev_btn", width="stretch"):
                st.session_state.tut_step_idx -= 1
                st.session_state.tut_dir = "prev"
                st.rerun(scope="fragment")
        else:
            st.button("❮ Tahap Awal", key="tut_start_disabled", disabled=True, width="stretch")

    with c_try:
        if st.button(f"Buka [{step['target_menu']}] & Uji ❯", key="tut_try_now", type="primary", width="stretch"):
            st.session_state.active_menu = step["target_menu"]
            st.session_state.coach_tip_text = f"{step['judul']} — {step['aksi_tombol']}"
            st.session_state.popup_tutorial_tampil = True
            st.rerun()

    with c_next:
        if idx < total - 1:
            if st.button("Berikutnya ❯", key="tut_next_btn", width="stretch"):
                st.session_state.tut_step_idx += 1
                st.session_state.tut_dir = "next"
                st.rerun(scope="fragment")
        else:
            if st.button("Selesai ✓", key="tut_finish_btn", width="stretch"):
                st.session_state.tut_step_idx = 0
                st.session_state.tut_dir = "next"
                st.session_state.popup_tutorial_tampil = True
                st.rerun()

if "popup_tutorial_tampil" not in st.session_state:
    st.session_state.popup_tutorial_tampil = False

if not st.session_state.popup_tutorial_tampil:
    st.session_state.popup_tutorial_tampil = True
    tampilkan_popup_tutorial()

# ==============================================================================
# 3. DATA IDENTITAS KELOMPOK & KATALOG 10 GOLONGAN MATERIAL
# ==============================================================================
TEAM_MEMBERS = [
    {
        "nama": "Azkia Alika Reisyam",
        "kelas": "Fisika B",
        "peran": "Arsitektur Algoritma Klasifikasi, Konfigurasi Model & Evaluasi Performa",
        "kontribusi": "Merancang arsitektur klasifikasi Random Forest & K-Nearest Neighbors, penyetelan hiperparameter, serta evaluasi metrik akurasi dan matriks konfusi."
    },
    {
        "nama": "Thalita Diana Male",
        "kelas": "Fisika B",
        "peran": "Pengolahan Dataset 200 Spesimen, Eksplorasi Data & Simulasi Fisika",
        "kontribusi": "Menyusun kurasi 200 spesimen material dari literatur fisika, modul impor/ekspor data CSV/Excel, serta pemodelan 4 simulasi eksperimen fisika."
    },
    {
        "nama": "Hytalita Dwi Apriliani Efendi",
        "kelas": "Fisika B",
        "peran": "Klasifikasi Visual Kamera, Antarmuka Laboratorium & Dokumentasi Sistem",
        "kontribusi": "Mengembangkan modul ekstraksi fitur pantulan permukaan kamera/foto, desain visualisasi interaktif 3D/2D, serta dokumentasi metodologi sistem."
    },
]

CATEGORY_INFO = {
    "Logam": {
        "ciri": "Berat, mengilap, ulet (bisa ditempa), penghantar listrik & panas yang sangat baik.",
        "contoh": "Baja Karbon, Aluminium, Tembaga, Titanium",
        "densitas": "2.7 – 8.9 g/cm³",
        "leleh": "650 – 1660 °C"
    },
    "Polimer": {
        "ciri": "Ringan, mudah dibentuk, isolator listrik, dan titik leleh relatif rendah.",
        "contoh": "HDPE, Polikarbonat, Nilon, Akrilik (PMMA)",
        "densitas": "0.9 – 1.4 g/cm³",
        "leleh": "130 – 270 °C"
    },
    "Keramik": {
        "ciri": "Sangat keras, tahan suhu tinggi, tahan korosi, namun bersifat getas.",
        "contoh": "Alumina, Silikon Karbida, Zirkonia, Porselen",
        "densitas": "2.4 – 5.7 g/cm³",
        "leleh": "1400 – 2730 °C"
    },
    "Komposit": {
        "ciri": "Gabungan dua atau lebih bahan untuk menghasilkan rasio kuat-terhadap-berat tinggi.",
        "contoh": "Serat Karbon (CFRP), Fiberglass (GFRP), Beton",
        "densitas": "1.5 – 2.5 g/cm³",
        "leleh": "300 – 1200 °C"
    },
    "Semikonduktor": {
        "ciri": "Daya hantar listrik berada di antara konduktor dan isolator, sensitif terhadap suhu.",
        "contoh": "Silikon Kristal (Si), Germanium, Galium Arsenida",
        "densitas": "2.3 – 5.3 g/cm³",
        "leleh": "938 – 1414 °C"
    },
    "Elastomer": {
        "ciri": "Sangat elastis, mampu meregang berulang kali dan kembali ke bentuk semula.",
        "contoh": "Karet Alam, Silikon Karet, Neoprena, Poliuretan",
        "densitas": "0.9 – 1.3 g/cm³",
        "leleh": "120 – 220 °C"
    },
    "Kaca & Amorf": {
        "ciri": "Struktur atom tidak beraturan (amorf), transparan, keras, dan isolator termal.",
        "contoh": "Kaca Borosilikat, Kaca Soda-Kapur, Kuarsa Lebur",
        "densitas": "2.2 – 2.6 g/cm³",
        "leleh": "700 – 1600 °C"
    },
    "Biomaterial": {
        "ciri": "Kompatibel dengan jaringan tubuh makhluk hidup, tidak beracun, dan stabil.",
        "contoh": "Hidroksiapatit, PLA Medis, Kolagen Sintetis",
        "densitas": "1.1 – 3.1 g/cm³",
        "leleh": "160 – 1100 °C"
    },
    "Material Magnetik": {
        "ciri": "Merespons kuat medan magnet luar dan mampu mempertahankan kemagnetan.",
        "contoh": "Neodimium (NdFeB), Ferit Keras, Baja Silikon",
        "densitas": "4.8 – 7.7 g/cm³",
        "leleh": "1100 – 1500 °C"
    },
    "Refraktori": {
        "ciri": "Tahan panas ekstrem di atas 2000 °C tanpa mengalami deformasi struktur.",
        "contoh": "Tungsten (Wolfram), Molibdenum, Grafit Teknis",
        "densitas": "2.2 – 19.3 g/cm³",
        "leleh": "2620 – 3650 °C"
    }
}

@st.cache_data
def generate_200_materials() -> pd.DataFrame:
    np.random.seed(42)
    seeds = [
        ("Baja Karbon AISI 1045", "Logam", 7.85, 6.2, 50.0, 205.0, 1450, 180, 0.92, 0.00, 1.2, 2.1),
        ("Aluminium 6061", "Logam", 2.70, 25.0, 167.0, 69.0, 650, 95, 0.90, 0.00, 2.8, 8.2),
        ("Tembaga Elektrolitik", "Logam", 8.96, 58.0, 398.0, 117.0, 1085, 50, 0.95, 0.00, 9.5, 3.8),
        ("Polietilena (HDPE)", "Polimer", 0.95, 1e-15, 0.48, 1.1, 130, 5, 0.12, 0.25, 1.6, 1.9),
        ("Polikarbonat (PC)", "Polimer", 1.20, 1e-16, 0.20, 2.4, 265, 18, 0.20, 0.88, 4.2, 5.5),
        ("Alumina (Al2O3)", "Keramik", 3.95, 1e-14, 30.0, 370.0, 2072, 1600, 0.15, 0.05, 18.0, 7.5),
        ("Silikon Karbida (SiC)", "Keramik", 3.21, 1e-4, 120.0, 410.0, 2730, 2400, 0.30, 0.00, 25.0, 9.2),
        ("Serat Karbon (CFRP)", "Komposit", 1.55, 0.05, 7.0, 135.0, 350, 85, 0.28, 0.00, 48.0, 24.0),
        ("Fiberglass (GFRP)", "Komposit", 1.85, 1e-13, 0.35, 26.0, 300, 45, 0.18, 0.20, 8.5, 4.6),
        ("Silikon Kristal (Si)", "Semikonduktor", 2.33, 4.3e-4, 149.0, 130.0, 1414, 950, 0.68, 0.00, 55.0, 32.0),
        ("Galium Arsenida (GaAs)", "Semikonduktor", 5.32, 1e-6, 55.0, 85.0, 1238, 720, 0.65, 0.00, 120.0, 45.0),
        ("Karet Silikon Medis", "Elastomer", 1.15, 1e-15, 0.22, 0.05, 200, 3, 0.10, 0.35, 12.0, 4.1),
        ("Karet Alam Vulkanisat", "Elastomer", 0.93, 1e-14, 0.15, 0.02, 140, 2, 0.08, 0.00, 2.4, 1.5),
        ("Kaca Borosilikat", "Kaca & Amorf", 2.23, 1e-15, 1.14, 64.0, 820, 550, 0.22, 0.94, 3.2, 1.4),
        ("Kuarsa Lebur (Fused Silica)", "Kaca & Amorf", 2.20, 1e-16, 1.38, 72.0, 1600, 620, 0.25, 0.96, 19.0, 5.2),
        ("Hidroksiapatit (HA)", "Biomaterial", 3.16, 1e-12, 1.25, 110.0, 1100, 480, 0.14, 0.05, 65.0, 8.9),
        ("Asam Polilaktat (PLA)", "Biomaterial", 1.24, 1e-15, 0.13, 3.5, 175, 16, 0.18, 0.60, 4.5, 2.2),
        ("Magnet Neodimium (NdFeB)", "Material Magnetik", 7.50, 0.67, 9.0, 160.0, 1180, 580, 0.82, 0.00, 75.0, 29.0),
        ("Barium Ferit (BaFe12O19)", "Material Magnetik", 4.90, 1e-6, 4.2, 150.0, 1350, 700, 0.25, 0.00, 6.8, 4.4),
        ("Tungsten Murni (W)", "Refraktori", 19.25, 18.2, 173.0, 411.0, 3422, 350, 0.89, 0.00, 42.0, 18.5),
    ]

    rows = []
    for i in range(200):
        s = seeds[i % len(seeds)]
        batch = (i // len(seeds)) + 1
        noise = lambda sc: np.random.normal(1.0, sc)

        nama = f"{s[0]} #{i+1:03d}" if batch > 1 else s[0]
        dens = round(max(0.2, s[2] * noise(0.035)), 3)
        k_lis = max(1e-18, s[3] * noise(0.07))
        k_ter = round(max(0.05, s[4] * noise(0.05)), 2)
        mod_e = round(max(0.01, s[5] * noise(0.045)), 2)
        leleh = int(max(90, s[6] * noise(0.025)))
        keras = int(max(2, s[7] * noise(0.05)))
        kilap = round(float(np.clip(s[8] + np.random.normal(0, 0.025), 0.0, 1.0)), 2)
        transp = round(float(np.clip(s[9] + np.random.normal(0, 0.025), 0.0, 1.0)), 2)
        harga = round(max(0.2, s[10] * noise(0.06)), 2)
        co2 = round(max(0.1, s[11] * noise(0.06)), 2)

        sifat_listrik = (
            "Konduktor Baik" if k_lis > 1.0
            else "Semikonduktor" if k_lis > 1e-7
            else "Isolator"
        )
        tampilan = (
            "Transparan" if transp > 0.7
            else "Kilap Logam" if kilap > 0.6
            else "Buram / Doff"
        )

        rows.append({
            "Kode Sampel": f"MAT-{i+1:03d}",
            "Nama Material": nama,
            "Golongan": s[1],
            "Densitas (g/cm³)": dens,
            "Konduktivitas Listrik (MS/m)": k_lis,
            "Konduktivitas Termal (W/m·K)": k_ter,
            "Modulus Young (GPa)": mod_e,
            "Titik Leleh (°C)": leleh,
            "Kekerasan (HV)": keras,
            "Indeks Kilap": kilap,
            "Transparansi": transp,
            "Sifat Listrik": sifat_listrik,
            "Tampilan Visual": tampilan,
            "Estimasi Harga (USD/kg)": harga,
            "Jejak Karbon (kg CO2/kg)": co2,
        })

    return pd.DataFrame(rows)


if "df_mat" not in st.session_state:
    st.session_state.df_mat = generate_200_materials()
if "active_menu" not in st.session_state:
    st.session_state.active_menu = "Beranda"
if "mode_impor" not in st.session_state:
    st.session_state.mode_impor = "Gabungkan dengan dataset aktif"
if "sumber_kamera" not in st.session_state:
    st.session_state.sumber_kamera = "Kamera Webcam Langsung"

default_sliders = {
    "sl_dens": 2.70,
    "sl_term": 165.0,
    "sl_mod": 70.0,
    "sl_leleh": 650,
    "sl_keras": 95,
    "sl_kilap": 0.88,
}
for k_s, v_s in default_sliders.items():
    if k_s not in st.session_state:
        st.session_state[k_s] = v_s

df = st.session_state.df_mat

# ==============================================================================
# 4. HERO BANNER ARSIP, TOMBOL PANDUAN & NAVIGASI TERPUSAT
# ==============================================================================
st.markdown("""
<div class="hero-wrapper">
    <div class="hero-pill">LABORATORIUM INTERAKTIF FISIKA MATERIAL • AZKIA, THALITA, HYTALITA FISIKA B</div>
    <div class="hero-title">Klasifikasi Material Berdasarkan Sifat Fisis</div>
    <div class="hero-desc">
        Platform laboratorium virtual untuk mengeksplorasi, mengklasifikasikan, dan mensimulasikan 10 golongan material
        berdasarkan parameter fisis terukur, analisis AI, penglihatan kamera, serta hukum-hukum fisika dasar.
    </div>
    <div class="hero-tags">
        <span class="hero-tag-item">200 Spesimen Arsip</span>
        <span class="hero-tag-item">Klasifikasi AI & Preset Lab</span>
        <span class="hero-tag-item">Uji Rangkaian Listrik & Hooke</span>
        <span class="hero-tag-item">Simulasi Archimedes & Kamera</span>
    </div>
</div>
""", unsafe_allow_html=True)

menu_items = ["Beranda", "Data Material", "Klasifikasi", "Visual & Kamera", "Simulasi & Grafik", "Panduan & About Us"]
nav_cols = st.columns(len(menu_items) + 1)
for idx, item_name in enumerate(menu_items):
    with nav_cols[idx]:
        btn_type = "primary" if st.session_state.active_menu == item_name else "secondary"
        if st.button(item_name, key=f"nav_{item_name}", type=btn_type, width="stretch"):
            st.session_state.active_menu = item_name
            st.rerun()

with nav_cols[-1]:
    if st.button("Tutorial Interaktif", key="btn_open_tutorial", width="stretch"):
        st.session_state.tut_step_idx = 0
        st.session_state.tut_dir = "next"
        tampilkan_popup_tutorial()

# Pita Penyelidikan Aktif apabila pengguna baru menekan "Buka [...] & Uji" dari Pop-up
if st.session_state.coach_tip_text:
    cb_col1, cb_col2, cb_col3 = st.columns([3.4, 1.05, 0.75])
    with cb_col1:
        st.markdown(f"""
        <div class="coach-banner">
            <b>Panduan Praktik Aktif:</b> {st.session_state.coach_tip_text}
        </div>
        """, unsafe_allow_html=True)
    with cb_col2:
        if st.button("Tahap Berikutnya ❯", key="coach_next", type="primary", width="stretch"):
            st.session_state.tut_step_idx = (st.session_state.tut_step_idx + 1) % len(TUTORIAL_STEPS)
            st.session_state.tut_dir = "next"
            tampilkan_popup_tutorial()
    with cb_col3:
        if st.button("Tutup Panduan", key="coach_close", width="stretch"):
            st.session_state.coach_tip_text = ""
            st.rerun()

menu = st.session_state.active_menu
st.markdown("<hr style='border: 1px solid #C5A880; margin: 0.9rem 0 1.2rem 0;'>", unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 1: BERANDA
# ==============================================================================
if menu == "Beranda":
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'<div class="blue-card"><div class="kpi-label">Total Spesimen</div><div class="kpi-num">{len(df)} Data</div><div class="kpi-sub">Arsip aktif siap uji</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown('<div class="blue-card"><div class="kpi-label">Golongan Material</div><div class="kpi-num">10 Kelas</div><div class="kpi-sub">Klasifikasi fisika lengkap</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown('<div class="blue-card"><div class="kpi-label">Parameter Fisis</div><div class="kpi-num">10 Sifat</div><div class="kpi-sub">Termal, listrik, optik, mekanik</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown('<div class="blue-card"><div class="kpi-label">Modul Simulasi Lab</div><div class="kpi-num">4 Eksperimen</div><div class="kpi-sub">Archimedes, Listrik, Hooke, Panas</div></div>', unsafe_allow_html=True)

    # Identitas Kelompok Langsung di Halaman Utama
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Identitas Kelompok Pengembang — Kelas Fisika B</div>
        <div class="section-box-sub">Tim penyusun proyek sistem klasifikasi material berbasis sifat fisis.</div>
    </div>
    """, unsafe_allow_html=True)

    cols_team_home = st.columns(3)
    for idx_m, member in enumerate(TEAM_MEMBERS):
        with cols_team_home[idx_m]:
            st.markdown(f"""
            <div class="compare-card" style="min-height: 170px;">
                <div class="kpi-label">Anggota {idx_m + 1} • {member['kelas']}</div>
                <div class="cat-title" style="font-size:1.15rem; margin-top:0.2rem;">{member['nama']}</div>
                <div class="cat-body" style="font-size:0.88rem;">{member['peran']}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Perbandingan Cepat Antar Material (Head-to-Head)</div>
        <div class="section-box-sub">Pilih dua spesimen berbeda untuk membandingkan densitas, titik leleh, kekakuan, dan daya hantar panasnya secara berdampingan.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        pilih_a, pilih_b = st.columns(2)
        daftar_mat = df["Nama Material"].tolist()
        with pilih_a:
            mat_a_nama = st.selectbox("Material Pertama (A):", daftar_mat, index=0, key="home_cmp_a")
        with pilih_b:
            mat_b_nama = st.selectbox("Material Kedua (B):", daftar_mat, index=3, key="home_cmp_b")

        row_a = df[df["Nama Material"] == mat_a_nama].iloc[0]
        row_b = df[df["Nama Material"] == mat_b_nama].iloc[0]

        ca, cb = st.columns(2)
        with ca:
            st.markdown(f"""
            <div class="compare-card">
                <div class="kpi-label">Spesimen A • {row_a['Golongan']}</div>
                <div class="cat-title" style="font-size:1.22rem;margin-top:0.2rem;">{row_a['Nama Material']}</div>
                <div class="cat-body">
                    Densitas: <b>{row_a['Densitas (g/cm³)']} g/cm³</b><br>
                    Konduktivitas Termal: <b>{row_a['Konduktivitas Termal (W/m·K)']} W/m·K</b><br>
                    Modulus Young: <b>{row_a['Modulus Young (GPa)']} GPa</b><br>
                    Titik Leleh: <b>{row_a['Titik Leleh (°C)']} °C</b> • Sifat: <b>{row_a['Sifat Listrik']}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)
        with cb:
            st.markdown(f"""
            <div class="compare-card">
                <div class="kpi-label">Spesimen B • {row_b['Golongan']}</div>
                <div class="cat-title" style="font-size:1.22rem;margin-top:0.2rem;">{row_b['Nama Material']}</div>
                <div class="cat-body">
                    Densitas: <b>{row_b['Densitas (g/cm³)']} g/cm³</b><br>
                    Konduktivitas Termal: <b>{row_b['Konduktivitas Termal (W/m·K)']} W/m·K</b><br>
                    Modulus Young: <b>{row_b['Modulus Young (GPa)']} GPa</b><br>
                    Titik Leleh: <b>{row_b['Titik Leleh (°C)']} °C</b> • Sifat: <b>{row_b['Sifat Listrik']}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

        ringan_winner = mat_a_nama if row_a["Densitas (g/cm³)"] < row_b["Densitas (g/cm³)"] else mat_b_nama
        kaku_winner = mat_a_nama if row_a["Modulus Young (GPa)"] > row_b["Modulus Young (GPa)"] else mat_b_nama
        panas_winner = mat_a_nama if row_a["Titik Leleh (°C)"] > row_b["Titik Leleh (°C)"] else mat_b_nama
        st.info(f"**Catatan Perbandingan:** Lebih ringan: **{ringan_winner}** | Lebih kaku: **{kaku_winner}** | Lebih tahan panas: **{panas_winner}**")

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Visualisasi Struktur 3D & Kurva Sebaran 10 Golongan</div>
        <div class="section-box-sub">Putar model kisi kristal 3D dengan mouse dan amati sebaran jumlah spesimen pada kurva di sampingnya.</div>
    </div>
    """, unsafe_allow_html=True)

    col_3d, col_curve = st.columns([1, 1.35])
    with col_3d:
        with st.container(border=True):
            struktur = st.selectbox("Pilih Model Kisi 3D Interaktif:", [
                "Kubus Berpusat Badan (BCC — Logam)",
                "Rantai Polimer Fleksibel",
                "Kisi Kristal Ionik (Keramik)"
            ])
            if "BCC" in struktur:
                pts = np.array([
                    [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                    [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1],
                    [0.5, 0.5, 0.5]
                ])
                warna_titik = ["#8C6D46"] * 8 + ["#7C2D12"]
            elif "Polimer" in struktur:
                t = np.linspace(0, 4 * np.pi, 18)
                pts = np.column_stack([np.cos(t) * 0.4 + 0.5, np.sin(t) * 0.4 + 0.5, np.linspace(0, 1.5, 18)])
                warna_titik = ["#7C2D12"] * 18
            else:
                grid = [(x, y, z) for x in [0, 0.5, 1] for y in [0, 0.5, 1] for z in [0, 0.5, 1]]
                pts = np.array(grid)
                warna_titik = ["#7C2D12" if (i % 2 == 0) else "#B68F54" for i in range(len(pts))]

            fig_3d = go.Figure(data=[go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="markers",
                marker=dict(size=10, color=warna_titik, opacity=0.95, line=dict(width=1.5, color="#F7F0E6"))
            )])
            fig_3d.update_layout(
                height=320, margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="#FAF5EC",
                font=dict(family="Lora", size=12, color="#2B2118"),
                scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z")
            )
            st.plotly_chart(fig_3d, width="stretch")

    with col_curve:
        with st.container(border=True):
            dist_df = df["Golongan"].value_counts().reset_index()
            dist_df.columns = ["Golongan", "Jumlah Sampel"]
            fig_area = px.area(
                dist_df, x="Golongan", y="Jumlah Sampel", markers=True,
                title="Kurva Distribusi Spesimen per Golongan Material"
            )
            fig_area.update_traces(line_color="#7C2D12", line_width=3, fillcolor="rgba(124, 45, 18, 0.18)", line_shape="spline")
            fig_area.update_layout(
                height=395, plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC",
                font=dict(family="Lora", size=12, color="#2B2118"),
                xaxis_title="", yaxis_title="Jumlah Sampel"
            )
            st.plotly_chart(fig_area, width="stretch")

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Mengenal 10 Golongan Material Berdasarkan Sifat Fisis</div>
        <div class="section-box-sub">Katalog ciri utama, contoh benda sehari-hari, rentang densitas, dan titik leleh setiap golongan.</div>
    </div>
    """, unsafe_allow_html=True)

    cat_items = list(CATEGORY_INFO.items())
    for row_start in range(0, len(cat_items), 2):
        c_left, c_right = st.columns(2)
        for idx_col, col_box in enumerate([c_left, c_right]):
            if row_start + idx_col < len(cat_items):
                nama_gol, detail = cat_items[row_start + idx_col]
                with col_box:
                    st.markdown(f"""
                    <div class="cat-card">
                        <div class="cat-title">{nama_gol}</div>
                        <div class="cat-body">
                            {detail['ciri']}<br>
                            <b>Contoh:</b> {detail['contoh']} •
                            <b>Densitas:</b> {detail['densitas']} •
                            <b>Titik Leleh:</b> {detail['leleh']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Panduan Singkat & Lisensi Dataset</div>
        <div class="section-box-sub">Langkah penggunaan aplikasi serta atribusi sumber data fisika material.</div>
    </div>
    """, unsafe_allow_html=True)

    p_col, l_col = st.columns(2)
    with p_col:
        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">Panduan Cepat Penggunaan</div>
            <div class="cat-body">
                1. Klik tombol <b>Tutorial Interaktif</b> di bilah atas kapan saja untuk meninjau peragaan layar tahap I – VI.<br>
                2. Buka menu <b>Data Material</b> untuk melihat 200 sampel bawaan atau mengunggah file CSV/Excel Anda.<br>
                3. Gunakan menu <b>Klasifikasi</b> untuk menguji preset laboratorium, slider sifat fisis, dan melihat faktor penentu AI.<br>
                4. Buka menu <b>Panduan & About Us</b> untuk melihat dokumentasi metodologi lengkap, evaluasi performa model, dan galeri foto screenshot.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with l_col:
        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">Lisensi & Sumber Rujukan Data</div>
            <div class="cat-body">
                Dataset disusun untuk tujuan edukasi di bawah lisensi terbuka <b>Creative Commons Attribution 4.0 (CC BY 4.0)</b>.
                Rentang nilai fisis mengacu pada standar publikasi ilmiah dari <b>Materials Project</b> (CC BY 4.0),
                <b>NIST Materials Data Repository</b> (Public Domain), <b>MatWeb</b>, dan <b>ASM Handbook</b>.
            </div>
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 2: DATA MATERIAL
# ==============================================================================
elif menu == "Data Material":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Database 200+ Material & Impor Data Mandiri</div>
        <div class="section-box-sub">Jelajahi arsip referensi, unduh template Excel/CSV, atau unggah hasil praktikum Anda sendiri.</div>
    </div>
    """, unsafe_allow_html=True)

    t_lihat, t_unggah, t_tambah = st.tabs(["Jelajahi Data", "Unggah Excel / CSV Sendiri", "Tambah Sampel Manual"])

    with t_lihat:
        f1, f2, f3 = st.columns([1.4, 1, 1])
        with f1:
            q_nama = st.text_input("Cari nama material:", placeholder="Misal: Baja, Kaca, Silikon, Karet...")
        with f2:
            f_gol = st.multiselect("Filter Golongan:", list(CATEGORY_INFO.keys()), default=list(CATEGORY_INFO.keys()))
        with f3:
            f_lis = st.selectbox("Sifat Kelistrikan:", ["Semua", "Konduktor Baik", "Semikonduktor", "Isolator"])

        df_sub = df[df["Golongan"].isin(f_gol)]
        if q_nama:
            df_sub = df_sub[df_sub["Nama Material"].str.contains(q_nama, case=False, na=False)]
        if f_lis != "Semua":
            df_sub = df_sub[df_sub["Sifat Listrik"] == f_lis]

        st.dataframe(df_sub, width="stretch", height=400, hide_index=True)

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button("Unduh CSV", df_sub.to_csv(index=False).encode("utf-8"), "data-klasifikasi-material.csv", "text/csv", width="stretch")
        with d2:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                df_sub.to_excel(writer, index=False, sheet_name="Material")
            st.download_button("Unduh Template Excel (.xlsx)", buf.getvalue(), "template-material-200.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
        with d3:
            if st.button("Reset ke 200 Data Bawaan", width="stretch"):
                st.session_state.df_mat = generate_200_materials()
                st.rerun()

    with t_unggah:
        st.markdown('<div class="info-banner">Unggah file <b>.csv</b> atau <b>.xlsx</b> dengan kolom minimal: <b>Nama Material</b>, <b>Golongan</b>, <b>Densitas (g/cm³)</b>, <b>Konduktivitas Termal (W/m·K)</b>, <b>Modulus Young (GPa)</b>, dan <b>Titik Leleh (°C)</b>.</div>', unsafe_allow_html=True)
        file_up = st.file_uploader("Pilih file Excel atau CSV Anda", type=["csv", "xlsx"])
        if file_up is not None:
            try:
                new_df = pd.read_csv(file_up) if file_up.name.endswith(".csv") else pd.read_excel(file_up)
                defaults = {
                    "Kode Sampel": [f"USR-{i+1:03d}" for i in range(len(new_df))],
                    "Konduktivitas Listrik (MS/m)": 1e-10,
                    "Kekerasan (HV)": 120,
                    "Indeks Kilap": 0.35,
                    "Transparansi": 0.1,
                    "Sifat Listrik": "Isolator",
                    "Tampilan Visual": "Buram / Doff",
                    "Estimasi Harga (USD/kg)": 5.0,
                    "Jejak Karbon (kg CO2/kg)": 3.0,
                }
                for k_col, v_def in defaults.items():
                    if k_col not in new_df.columns:
                        new_df[k_col] = v_def
                st.dataframe(new_df.head(), width="stretch", hide_index=True)

                st.markdown("**Pilihan Impor Data:**")
                b_imp1, b_imp2 = st.columns(2)
                with b_imp1:
                    if st.button("Gabungkan dengan dataset aktif", key="btn_imp_gabung", type="primary" if st.session_state.mode_impor == "Gabungkan dengan dataset aktif" else "secondary", width="stretch"):
                        st.session_state.mode_impor = "Gabungkan dengan dataset aktif"
                        st.rerun()
                with b_imp2:
                    if st.button("Ganti seluruh dataset dengan file ini", key="btn_imp_ganti", type="primary" if st.session_state.mode_impor == "Ganti seluruh dataset dengan file ini" else "secondary", width="stretch"):
                        st.session_state.mode_impor = "Ganti seluruh dataset dengan file ini"
                        st.rerun()

                if st.button("Terapkan Dataset Sekarang", type="primary"):
                    st.session_state.df_mat = pd.concat([df, new_df], ignore_index=True) if st.session_state.mode_impor.startswith("Gabungkan") else new_df
                    st.success(f"Berhasil! Dataset aktif kini berjumlah {len(st.session_state.df_mat)} sampel.")
                    st.rerun()
            except Exception as err:
                st.error(f"Terjadi kesalahan saat membaca file: {err}")

    with t_tambah:
        with st.form("tambah_satu"):
            c1, c2 = st.columns(2)
            with c1:
                m_nama = st.text_input("Nama Material", "Perunggu Timah")
                m_gol = st.selectbox("Golongan", list(CATEGORY_INFO.keys()))
                m_dens = st.number_input("Densitas (g/cm³)", 0.1, 25.0, 8.7)
                m_term = st.number_input("Konduktivitas Termal (W/m·K)", 0.05, 500.0, 65.0)
            with c2:
                m_mod = st.number_input("Modulus Young (GPa)", 0.01, 600.0, 112.0)
                m_leleh = st.number_input("Titik Leleh (°C)", 50, 4000, 960)
                m_keras = st.number_input("Kekerasan (HV)", 1, 3000, 135)
                m_kilap = st.slider("Indeks Kilap (0 - 1)", 0.0, 1.0, 0.88)
            if st.form_submit_button("Simpan Material Baru", type="primary"):
                row_baru = pd.DataFrame([{
                    "Kode Sampel": f"MAT-{len(df)+1:03d}",
                    "Nama Material": m_nama,
                    "Golongan": m_gol,
                    "Densitas (g/cm³)": m_dens,
                    "Konduktivitas Listrik (MS/m)": 12.0 if m_gol == "Logam" else 1e-12,
                    "Konduktivitas Termal (W/m·K)": m_term,
                    "Modulus Young (GPa)": m_mod,
                    "Titik Leleh (°C)": m_leleh,
                    "Kekerasan (HV)": m_keras,
                    "Indeks Kilap": m_kilap,
                    "Transparansi": 0.0,
                    "Sifat Listrik": "Konduktor Baik" if m_gol == "Logam" else "Isolator",
                    "Tampilan Visual": "Kilap Logam" if m_kilap > 0.6 else "Buram / Doff",
                    "Estimasi Harga (USD/kg)": 8.0,
                    "Jejak Karbon (kg CO2/kg)": 4.5,
                }])
                st.session_state.df_mat = pd.concat([df, row_baru], ignore_index=True)
                st.success(f"Material {m_nama} berhasil ditambahkan!")
                st.rerun()

# ==============================================================================
# HALAMAN 3: KLASIFIKASI
# ==============================================================================
elif menu == "Klasifikasi":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Klasifikasi Otomatis & Preset Spesimen Laboratorium</div>
        <div class="section-box-sub">Uji spesimen cepat lewat tombol preset atau atur slider sifat fisis untuk melihat prediksi AI dan bobot parameter penentu.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**Pilih Spesimen Uji Cepat (Preset Laboratorium):**")
        p1, p2, p3, p4, p5 = st.columns(5)
        presets = [
            ("Tembaga Murni", {"sl_dens": 8.95, "sl_term": 398.0, "sl_mod": 117.0, "sl_leleh": 1085, "sl_keras": 50, "sl_kilap": 0.95}),
            ("Serat Karbon", {"sl_dens": 1.55, "sl_term": 7.0, "sl_mod": 135.0, "sl_leleh": 350, "sl_keras": 85, "sl_kilap": 0.28}),
            ("Tungsten Roket", {"sl_dens": 19.25, "sl_term": 173.0, "sl_mod": 411.0, "sl_leleh": 3420, "sl_keras": 350, "sl_kilap": 0.89}),
            ("Kaca Borosilikat", {"sl_dens": 2.23, "sl_term": 1.15, "sl_mod": 64.0, "sl_leleh": 820, "sl_keras": 550, "sl_kilap": 0.22}),
            ("Karet Silikon", {"sl_dens": 1.15, "sl_term": 0.22, "sl_mod": 0.05, "sl_leleh": 200, "sl_keras": 5, "sl_kilap": 0.10}),
        ]
        for idx_p, (p_label, p_vals) in enumerate(presets):
            with [p1, p2, p3, p4, p5][idx_p]:
                if st.button(p_label, key=f"preset_{idx_p}", width="stretch"):
                    for k_v, val_v in p_vals.items():
                        st.session_state[k_v] = val_v
                    st.rerun()

    fitur = ["Densitas (g/cm³)", "Konduktivitas Termal (W/m·K)", "Modulus Young (GPa)", "Titik Leleh (°C)", "Kekerasan (HV)", "Indeks Kilap"]
    X = df[fitur].fillna(0)
    y = df["Golongan"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    col_kiri, col_kanan = st.columns([1.05, 1])
    with col_kiri:
        with st.container(border=True):
            model_pilihan = st.selectbox("Metode Klasifikasi:", ["Random Forest (Akurasi Tinggi)", "K-Nearest Neighbors (Kemiripan Tetangga)"])
            rf_model = RandomForestClassifier(n_estimators=120, random_state=42).fit(X_train, y_train)
            clf = rf_model if model_pilihan.startswith("Random") else KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
            akurasi = accuracy_score(y_test, clf.predict(X_test)) * 100

            st.markdown("**Parameter Sifat Fisis Benda:**")
            v_dens = st.slider("Densitas / Massa Jenis (g/cm³)", 0.5, 20.0, step=0.05, key="sl_dens")
            v_term = st.slider("Konduktivitas Termal (W/m·K)", 0.1, 400.0, step=1.0, key="sl_term")
            v_mod = st.slider("Modulus Young / Kekakuan (GPa)", 0.02, 450.0, step=1.0, key="sl_mod")
            v_leleh = st.slider("Titik Leleh (°C)", 100, 3500, step=10, key="sl_leleh")
            v_keras = st.slider("Kekerasan (HV)", 2, 2500, step=5, key="sl_keras")
            v_kilap = st.slider("Kilap Permukaan (0 = Doff, 1 = Mengilap)", 0.0, 1.0, step=0.02, key="sl_kilap")

    with col_kanan:
        sampel_uji = pd.DataFrame([[v_dens, v_term, v_mod, v_leleh, v_keras, v_kilap]], columns=fitur)
        hasil_gol = clf.predict(sampel_uji)[0]
        proba = clf.predict_proba(sampel_uji)[0]

        st.markdown(f"""
        <div class="hero-wrapper" style="padding:1.5rem;text-align:left;margin-bottom:0.95rem;">
            <div class="hero-pill" style="margin-bottom:0.45rem;">AKURASI MODEL UJI: {akurasi:.1f}%</div>
            <div class="hero-sub-label">Golongan Material Terdeteksi:</div>
            <div class="hero-result-title">{hasil_gol}</div>
            <div class="hero-result-sub">Keyakinan Prediksi: <b>{max(proba)*100:.1f}%</b></div>
        </div>
        """, unsafe_allow_html=True)

        with st.container(border=True):
            if hasil_gol in CATEGORY_INFO:
                st.info(f"**Catatan Arsip:** {CATEGORY_INFO[hasil_gol]['ciri']}")

            imp_df = pd.DataFrame({
                "Parameter Fisis": ["Densitas", "Konduktivitas Termal", "Modulus Young", "Titik Leleh", "Kekerasan (HV)", "Indeks Kilap"],
                "Kontribusi (%)": np.round(rf_model.feature_importances_ * 100, 1)
            }).sort_values("Kontribusi (%)", ascending=True)
            fig_imp = px.bar(
                imp_df, x="Kontribusi (%)", y="Parameter Fisis", orientation="h",
                text="Kontribusi (%)", color_discrete_sequence=["#7C2D12"],
                title="Bobot Sifat Fisis Penentu Klasifikasi AI"
            )
            fig_imp.update_traces(textposition="outside")
            fig_imp.update_layout(height=230, margin=dict(l=10, r=25, t=35, b=10), plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC", font=dict(family="Lora", size=11, color="#2B2118"))
            st.plotly_chart(fig_imp, width="stretch")

            dists = np.linalg.norm((X - sampel_uji.values) / (X.std().replace(0, 1)), axis=1)
            top3 = df.iloc[np.argsort(dists)[:3]][["Nama Material", "Golongan", "Densitas (g/cm³)", "Titik Leleh (°C)"]]
            st.markdown("**3 Spesimen Paling Mirip di Database:**")
            st.dataframe(top3, width="stretch", hide_index=True)

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Rekomendasi Material Berdasarkan Kebutuhan Proyek</div>
        <div class="section-box-sub">Pilih kriteria desain yang diinginkan untuk menyaring kandidat material terbaik secara otomatis.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        kebutuhan = st.selectbox("Pilih Kebutuhan Desain:", [
            "Ringan, kuat, dan tidak mudah berkarat (Rangka sepeda / drone)",
            "Tahan panas sangat tinggi di atas 2000 °C (Tungku / nosel)",
            "Transparan, ringan, dan tidak mudah pecah (Pelindung wajah / lensa)",
            "Penghantar listrik terbaik untuk kabel dan komponen elektronik"
        ])
        if kebutuhan.startswith("Ringan"):
            rek = df[(df["Densitas (g/cm³)"] < 3.0) & (df["Modulus Young (GPa)"] > 25)].head(5)
        elif kebutuhan.startswith("Tahan panas"):
            rek = df[df["Titik Leleh (°C)"] > 2000].head(5)
        elif kebutuhan.startswith("Transparan"):
            rek = df[(df["Transparansi"] > 0.7) & (df["Densitas (g/cm³)"] < 2.5)].head(5)
        else:
            rek = df.sort_values("Konduktivitas Listrik (MS/m)", ascending=False).head(5)
        st.dataframe(rek[["Nama Material", "Golongan", "Densitas (g/cm³)", "Modulus Young (GPa)", "Titik Leleh (°C)"]], width="stretch", hide_index=True)

# ==============================================================================
# HALAMAN 4: VISUAL & KAMERA
# ==============================================================================
elif menu == "Visual & Kamera":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Klasifikasi Visual Menggunakan Kamera & Peta Sebaran Sifat Fisis</div>
        <div class="section-box-sub">Analisis kilap pantulan permukaan melalui kamera atau amati pemetaan antarparameter fisis.</div>
    </div>
    """, unsafe_allow_html=True)

    tab_cam, tab_map = st.tabs(["Uji Kamera & Foto Sampel", "Peta Sebaran 2D"])

    with tab_cam:
        st.markdown('<div class="info-banner">Gunakan kamera langsung atau unggah foto permukaan benda untuk mengecek tingkat kecerahan, pantulan kilap, dan komposisi warna RGB guna memperkirakan golongan material.</div>', unsafe_allow_html=True)

        st.markdown("**Pilih Sumber Gambar:**")
        c_s1, c_s2 = st.columns(2)
        with c_s1:
            if st.button("Kamera Webcam Langsung", key="btn_cam_live", type="primary" if st.session_state.sumber_kamera == "Kamera Webcam Langsung" else "secondary", width="stretch"):
                st.session_state.sumber_kamera = "Kamera Webcam Langsung"
                st.rerun()
        with c_s2:
            if st.button("Unggah Foto Sampel", key="btn_cam_upload", type="primary" if st.session_state.sumber_kamera == "Unggah Foto Sampel" else "secondary", width="stretch"):
                st.session_state.sumber_kamera = "Unggah Foto Sampel"
                st.rerun()

        berkas_img = st.camera_input("Arahkan sampel material ke kamera") if st.session_state.sumber_kamera.startswith("Kamera") else st.file_uploader("Pilih file gambar (.jpg / .png)", type=["jpg", "jpeg", "png"])

        if berkas_img is not None:
            img = Image.open(berkas_img).convert("RGB")
            arr = np.array(img, dtype=np.float32) / 255.0
            r_mean, g_mean, b_mean = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
            brightness = (r_mean + g_mean + b_mean) / 3.0
            specular = float(np.clip(arr.std() * 2.2, 0.0, 1.0))

            c_img, c_res = st.columns([1, 1.2])
            with c_img:
                st.image(img, caption="Citra Bukti Sampel Uji", width="stretch")
            with c_res:
                m1, m2 = st.columns(2)
                m1.metric("Kecerahan Permukaan", f"{brightness*100:.1f}%")
                m2.metric("Indeks Kilap Pantulan", f"{specular:.2f}")

                if specular > 0.55 and brightness > 0.45:
                    est_gol = "Logam atau Material Magnetik"
                    ket = "Pantulan cahaya tinggi khas permukaan berikatan logam."
                elif brightness > 0.72 and specular <= 0.55:
                    est_gol = "Keramik Putih, Kaca, atau Polimer Terang"
                    ket = "Permukaan cerah dengan hamburan cahaya merata."
                else:
                    est_gol = "Polimer Gelap, Komposit Karbon, atau Elastomer"
                    ket = "Penyerapan cahaya dominan dengan pantulan difus rendah."

                st.success(f"**Estimasi Golongan Visual:** {est_gol}")
                st.write(ket)

                rgb_df = pd.DataFrame({
                    "Kanal Warna": ["Merah (R)", "Hijau (G)", "Cokelat/Sepia (B)"],
                    "Intensitas (%)": [round(r_mean * 100, 1), round(g_mean * 100, 1), round(b_mean * 100, 1)]
                })
                fig_rgb = px.bar(rgb_df, x="Kanal Warna", y="Intensitas (%)", color="Kanal Warna",
                                 color_discrete_sequence=["#7C2D12", "#5C4632", "#B68F54"])
                fig_rgb.update_layout(height=230, showlegend=False, plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC", font=dict(family="Lora", color="#2B2118"))
                st.plotly_chart(fig_rgb, width="stretch")

    with tab_map:
        kolom_num = ["Densitas (g/cm³)", "Konduktivitas Termal (W/m·K)", "Modulus Young (GPa)", "Titik Leleh (°C)", "Kekerasan (HV)"]
        sx, sy = st.columns(2)
        with sx:
            x_col = st.selectbox("Sumbu Horizontal (X):", kolom_num, index=0)
        with sy:
            y_col = st.selectbox("Sumbu Vertikal (Y):", kolom_num, index=2)

        fig_sc = px.scatter(
            df, x=x_col, y=y_col, color="Golongan", hover_name="Nama Material",
            log_x=True, log_y=True,
            color_discrete_sequence=["#7C2D12", "#3E2723", "#8C6D46", "#B68F54", "#4A5D23", "#5D4037", "#6D4C41", "#A1887F", "#8D6E63", "#D4AF37"],
            title=f"Peta Sebaran {x_col} terhadap {y_col}"
        )
        fig_sc.update_layout(height=480, plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC", font=dict(family="Lora", color="#2B2118"))
        st.plotly_chart(fig_sc, width="stretch")

# ==============================================================================
# HALAMAN 5: SIMULASI & GRAFIK
# ==============================================================================
elif menu == "Simulasi & Grafik":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Laboratorium Simulasi Fisika Material & Radar Komparasi</div>
        <div class="section-box-sub">Eksperimen bejana Archimedes, rangkaian listrik DC, uji tarik Hukum Hooke, konduksi Fourier, dan grafik radar.</div>
    </div>
    """, unsafe_allow_html=True)

    t_apung, t_listrik, t_tarik, t_adu, t_panas = st.tabs([
        "Uji Daya Apung (Archimedes)",
        "Uji Rangkaian Listrik",
        "Uji Tarik (Hukum Hooke)",
        "Perbandingan & Radar",
        "Konduksi Panas"
    ])

    with t_apung:
        col_ctrl, col_vis = st.columns([1, 1.15])
        with col_ctrl:
            mat_pilih = st.selectbox("Pilih Material Uji:", df["Nama Material"].tolist(), index=3)
            baris = df[df["Nama Material"] == mat_pilih].iloc[0]
            fluida = st.selectbox("Pilih Cairan Uji:", [
                "Air Murni (1.00 g/cm³)",
                "Air Laut (1.03 g/cm³)",
                "Minyak Kelapa (0.85 g/cm³)",
                "Gliserin (1.26 g/cm³)",
                "Air Raksa / Merkuri (13.60 g/cm³)"
            ])
            vol_cm3 = st.slider("Volume Benda Uji (cm³):", 10, 500, 100, 10)

            rho_f = (
                1.00 if "Air Murni" in fluida else
                1.03 if "Air Laut" in fluida else
                0.85 if "Minyak" in fluida else
                1.26 if "Gliserin" in fluida else 13.60
            )
            rho_b = float(baris["Densitas (g/cm³)"])
            g = 9.8
            massa_gram = rho_b * vol_cm3
            berat_n = (massa_gram / 1000.0) * g

            if rho_b < rho_f:
                rasio_celup = rho_b / rho_f
                status_apung = "TERAPUNG"
                gaya_apung_n = berat_n
                st.success(f"**STATUS: {status_apung}** — Densitas {mat_pilih} (**{rho_b} g/cm³**) lebih kecil dari cairan (**{rho_f} g/cm³**). Volume tercelup: **{rasio_celup*100:.1f}%**.")
            elif abs(rho_b - rho_f) < 0.02:
                rasio_celup = 1.0
                status_apung = "MELAYANG"
                gaya_apung_n = berat_n
                st.info(f"**STATUS: {status_apung}** — Densitas benda setara dengan cairan (**{rho_f} g/cm³**).")
            else:
                rasio_celup = 1.0
                status_apung = "TENGGELAM"
                gaya_apung_n = ((rho_f * vol_cm3) / 1000.0) * g
                st.warning(f"**STATUS: {status_apung}** — Densitas {mat_pilih} (**{rho_b} g/cm³**) lebih besar dari cairan (**{rho_f} g/cm³**).")

            m_f1, m_f2, m_f3 = st.columns(3)
            m_f1.metric("Massa Benda", f"{massa_gram:.1f} g")
            m_f2.metric("Berat Benda (W)", f"{berat_n:.2f} N")
            m_f3.metric("Gaya Apung (Fa)", f"{gaya_apung_n:.2f} N")

        with col_vis:
            permukaan_air = 6.5
            tinggi_balok = 2.2
            lebar_balok = 2.4
            x_kiri = 5.0 - (lebar_balok / 2.0)
            x_kanan = 5.0 + (lebar_balok / 2.0)

            if status_apung == "TERAPUNG":
                y_bawah = permukaan_air - (rasio_celup * tinggi_balok)
            elif status_apung == "MELAYANG":
                y_bawah = 3.2
            else:
                y_bawah = 1.05

            y_atas = y_bawah + tinggi_balok
            y_tengah = (y_bawah + y_atas) / 2.0
            warna_cairan = "rgba(182, 143, 84, 0.35)" if rho_f < 2.0 else "rgba(92, 70, 50, 0.55)"

            fig_bejana = go.Figure()
            fig_bejana.add_shape(type="rect", x0=2.0, y0=1.0, x1=8.0, y1=permukaan_air, fillcolor=warna_cairan, line=dict(width=0))
            fig_bejana.add_shape(type="line", x0=2.0, y0=permukaan_air, x1=8.0, y1=permukaan_air, line=dict(color="#8C6D46", width=3))
            fig_bejana.add_shape(type="line", x0=2.0, y0=9.2, x1=2.0, y1=1.0, line=dict(color="#2B2118", width=4))
            fig_bejana.add_shape(type="line", x0=2.0, y0=1.0, x1=8.0, y1=1.0, line=dict(color="#2B2118", width=4))
            fig_bejana.add_shape(type="line", x0=8.0, y0=1.0, x1=8.0, y1=9.2, line=dict(color="#2B2118", width=4))
            fig_bejana.add_shape(type="rect", x0=x_kiri, y0=y_bawah, x1=x_kanan, y1=y_atas, fillcolor="#7C2D12", line=dict(color="#2B2118", width=2))

            fig_bejana.add_annotation(x=5.0, y=y_atas + 1.1, ax=5.0, ay=y_atas, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=2.5, arrowcolor="#3A5A40")
            fig_bejana.add_annotation(x=5.0, y=y_atas + 1.35, text=f"Fa = {gaya_apung_n:.2f} N", showarrow=False, font=dict(color="#3A5A40", size=12, family="Lora"))
            fig_bejana.add_annotation(x=5.0, y=max(0.25, y_bawah - 0.85), ax=5.0, ay=y_bawah, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=2.5, arrowcolor="#2B2118")
            fig_bejana.add_annotation(x=5.0, y=max(0.1, y_bawah - 1.05), text=f"W = {berat_n:.2f} N", showarrow=False, font=dict(color="#2B2118", size=12, family="Lora"))
            fig_bejana.add_annotation(x=5.0, y=y_tengah, text=f"<b>{baris['Golongan']}</b><br>{rho_b} g/cm³", showarrow=False, font=dict(color="#F9F2E7", size=12, family="Lora"))
            fig_bejana.add_annotation(x=7.85, y=permukaan_air + 0.35, xanchor="right", text=f"Permukaan Cairan ({rho_f} g/cm³)", showarrow=False, font=dict(color="#5C4632", size=11, family="Lora"))

            fig_bejana.update_xaxes(range=[1.0, 9.0], visible=False)
            fig_bejana.update_yaxes(range=[0.0, 10.0], visible=False)
            fig_bejana.update_layout(title=f"Diagram Bejana Archimedes — Status: {status_apung}", height=410, margin=dict(l=10, r=10, t=45, b=10), plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC", font=dict(family="Lora", size=13, color="#2B2118"))
            st.plotly_chart(fig_bejana, width="stretch")

    with t_listrik:
        el_ctrl, el_vis = st.columns([1, 1.15])
        with el_ctrl:
            mat_el = st.selectbox("Pilih Spesimen Penghantar:", df["Nama Material"].tolist(), index=2, key="el_mat")
            r_el = df[df["Nama Material"] == mat_el].iloc[0]
            tegangan_v = st.slider("Tegangan Baterai DC (Volt):", 1.5, 24.0, 12.0, 0.5)
            sigma_ms = float(r_el["Konduktivitas Listrik (MS/m)"])

            sigma_s = max(sigma_ms * 1e6, 1e-12)
            hambatan_ohm = 0.1 / (sigma_s * 1e-4)
            arus_amp = tegangan_v / (hambatan_ohm + 2.0)

            if sigma_ms > 1.0:
                status_lampu = "LAMPU MENYALA TERANG (KONDUKTOR)"
                warna_bohlam = "#F59E0B"
                cahaya_aura = "rgba(245, 158, 11, 0.35)"
                st.success(f"**{status_lampu}** — Elektron bebas mengalir lancar melewati {mat_el}.")
            elif sigma_ms > 1e-7:
                status_lampu = "LAMPU MENYALA REDUP (SEMIKONDUKTOR)"
                warna_bohlam = "#D97706"
                cahaya_aura = "rgba(217, 119, 6, 0.16)"
                st.info(f"**{status_lampu}** — Menghantarkan arus terbatas sesuai celah pita energi.")
            else:
                status_lampu = "LAMPU PADAM (ISOLATOR)"
                warna_bohlam = "#A8A29E"
                cahaya_aura = "rgba(168, 162, 158, 0.05)"
                st.warning(f"**{status_lampu}** — Hambatan sangat besar menahan aliran arus listrik.")

            em1, em2 = st.columns(2)
            em1.metric("Konduktivitas (σ)", f"{sigma_ms:.2e} MS/m")
            em2.metric("Arus Rangkaian (I)", f"{arus_amp:.2f} A" if arus_amp >= 0.01 else "< 0.001 A")

        with el_vis:
            fig_el = go.Figure()
            fig_el.add_shape(type="rect", x0=2.0, y0=2.0, x1=8.0, y1=7.5, line=dict(color="#2B2118", width=4))
            fig_el.add_shape(type="rect", x0=1.5, y0=4.0, x1=2.5, y1=5.5, fillcolor="#7C2D12", line=dict(color="#2B2118", width=2))
            fig_el.add_annotation(x=1.2, y=4.75, text=f"<b>{tegangan_v} V</b>", showarrow=False, font=dict(color="#7C2D12", size=13, family="Lora"))
            fig_el.add_shape(type="rect", x0=3.7, y0=7.1, x1=6.3, y1=7.9, fillcolor="#8C6D46", line=dict(color="#2B2118", width=2))
            fig_el.add_annotation(x=5.0, y=8.35, text=f"Sampel: <b>{r_el['Golongan']}</b>", showarrow=False, font=dict(color="#2B2118", size=12, family="Lora"))
            fig_el.add_shape(type="circle", x0=7.1, y0=3.85, x1=8.9, y1=5.65, fillcolor=cahaya_aura, line=dict(width=0))
            fig_el.add_shape(type="circle", x0=7.5, y0=4.25, x1=8.5, y1=5.25, fillcolor=warna_bohlam, line=dict(color="#2B2118", width=2))
            fig_el.add_annotation(x=5.0, y=1.3, text=f"<b>{status_lampu}</b>", showarrow=False, font=dict(color="#7C2D12", size=13, family="Cinzel"))

            fig_el.update_xaxes(range=[0.5, 9.5], visible=False)
            fig_el.update_yaxes(range=[0.5, 9.2], visible=False)
            fig_el.update_layout(title="Simulasi Rangkaian Uji Daya Hantar Listrik DC", height=390, margin=dict(l=10, r=10, t=45, b=10), plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC")
            st.plotly_chart(fig_el, width="stretch")

    with t_tarik:
        hk_ctrl, hk_vis = st.columns([1, 1.15])
        with hk_ctrl:
            mat_hk = st.selectbox("Pilih Spesimen Uji Tarik:", df["Nama Material"].tolist(), index=11, key="hk_mat")
            r_hk = df[df["Nama Material"] == mat_hk].iloc[0]
            gaya_kn = st.slider("Gaya Tarik Beban (kN):", 1, 200, 50, 1)
            mod_gpa = float(r_hk["Modulus Young (GPa)"])

            tegangan_mpa = (gaya_kn * 1000.0) / 1e-4 / 1e6
            regangan = tegangan_mpa / (mod_gpa * 1000.0)
            pertambahan_persen = min(regangan * 100.0, 120.0)

            hm1, hm2 = st.columns(2)
            hm1.metric("Modulus Young (E)", f"{mod_gpa} GPa")
            hm2.metric("Pertambahan Panjang", f"{pertambahan_persen:.2f}%")

            if pertambahan_persen > 25.0:
                st.warning(f"**Sifat Sangat Elastis / Mulur:** {mat_hk} meregang signifikan saat ditarik gaya {gaya_kn} kN.")
            elif pertambahan_persen > 1.0:
                st.info(f"**Sifat Lentur Sedang:** Mengalami deformasi elastis terukur sebesar {pertambahan_persen:.2f}%.")
            else:
                st.success(f"**Sifat Sangat Kaku:** {mat_hk} mempertahankan bentuknya dengan perubahan panjang sangat kecil.")

        with hk_vis:
            panjang_awal = 4.0
            ekstra_visual = min(pertambahan_persen / 30.0, 3.2)
            panjang_akhir = panjang_awal + ekstra_visual

            fig_hk = go.Figure()
            fig_hk.add_shape(type="rect", x0=1.2, y0=3.5, x1=1.6, y1=6.5, fillcolor="#2B2118", line=dict(width=0))
            fig_hk.add_shape(type="rect", x0=1.6, y0=4.4, x1=1.6 + panjang_awal, y1=5.6, line=dict(color="#8C6D46", width=2, dash="dash"))
            fig_hk.add_shape(type="rect", x0=1.6, y0=4.55, x1=1.6 + panjang_akhir, y1=5.45, fillcolor="#7C2D12", line=dict(color="#2B2118", width=2))
            fig_hk.add_annotation(x=1.6 + panjang_akhir + 1.4, y=5.0, ax=1.6 + panjang_akhir, ay=5.0, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.4, arrowwidth=3, arrowcolor="#7C2D12")
            fig_hk.add_annotation(x=1.6 + panjang_akhir + 0.7, y=5.55, text=f"F = {gaya_kn} kN", showarrow=False, font=dict(color="#7C2D12", size=12, family="Lora"))
            fig_hk.add_annotation(x=3.6, y=3.7, text=f"Panjang Awal (L₀) vs Regangan (ΔL = {pertambahan_persen:.2f}%)", showarrow=False, font=dict(color="#5C4632", size=12, family="Lora"))

            fig_hk.update_xaxes(range=[0.8, 9.8], visible=False)
            fig_hk.update_yaxes(range=[2.5, 7.5], visible=False)
            fig_hk.update_layout(title="Visualisasi Deformasi Batang (Modulus Young)", height=380, margin=dict(l=10, r=10, t=45, b=10), plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC")
            st.plotly_chart(fig_hk, width="stretch")

    with t_adu:
        pilihan = st.multiselect(
            "Pilih 2 sampai 4 material untuk dibandingkan:",
            df["Nama Material"].tolist(),
            default=[df["Nama Material"].iloc[0], df["Nama Material"].iloc[1], df["Nama Material"].iloc[5], df["Nama Material"].iloc[3]]
        )
        if len(pilihan) >= 2:
            sub_adu = df[df["Nama Material"].isin(pilihan)].copy()

            g_radar, g_bar = st.columns(2)
            param_radar = ["Densitas (g/cm³)", "Konduktivitas Termal (W/m·K)", "Modulus Young (GPa)", "Titik Leleh (°C)", "Kekerasan (HV)"]

            with g_radar:
                fig_rad = go.Figure()
                palet_klasik = ["#7C2D12", "#2B2118", "#B68F54", "#4A5D23"]
                for idx_r, (_, r_item) in enumerate(sub_adu.iterrows()):
                    vals_norm = [
                        round((r_item[col] / max(df[col].max(), 1e-6)) * 100, 1)
                        for col in param_radar
                    ]
                    fig_rad.add_trace(go.Scatterpolar(
                        r=vals_norm + [vals_norm[0]],
                        theta=param_radar + [param_radar[0]],
                        fill="toself",
                        name=r_item["Nama Material"],
                        line=dict(color=palet_klasik[idx_r % len(palet_klasik)], width=2.5)
                    ))
                fig_rad.update_layout(
                    polar=dict(bgcolor="#FFFFFF", radialaxis=dict(visible=True, range=[0, 100])),
                    title="Profil Perbandingan Sifat Fisis (Skala Relatif %)",
                    height=380,
                    paper_bgcolor="#FAF5EC",
                    font=dict(family="Lora", size=12, color="#2B2118")
                )
                st.plotly_chart(fig_rad, width="stretch")

            with g_bar:
                param_pilih = st.selectbox("Pilih Parameter Grafik Batang:", param_radar, index=2)
                fig_cmp_bar = px.bar(
                    sub_adu,
                    x="Nama Material",
                    y=param_pilih,
                    color="Golongan",
                    text=param_pilih,
                    color_discrete_sequence=["#7C2D12", "#5C3D28", "#8C6D46", "#B68F54"],
                    title=f"Komparasi {param_pilih}"
                )
                fig_cmp_bar.update_traces(textposition="outside")
                fig_cmp_bar.update_layout(
                    height=330,
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FAF5EC",
                    font=dict(family="Lora", size=12, color="#2B2118")
                )
                st.plotly_chart(fig_cmp_bar, width="stretch")

            st.markdown("**Tabel Matriks Perbandingan Detail:**")
            tabel_t = sub_adu.set_index("Nama Material").T.astype(str)
            st.dataframe(tabel_t, width="stretch")
        else:
            st.warning("Silakan pilih minimal 2 material untuk menampilkan perbandingan.")

    with t_panas:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Simulasi Aliran Panas Batang (Hukum Fourier)**")
            m_p = st.selectbox("Spesimen Batang:", df["Nama Material"].tolist(), key="batang_panas")
            r_p = df[df["Nama Material"] == m_p].iloc[0]
            dt = st.slider("Beda Suhu Ujung Batang (°C):", 10, 500, 100)
            panjang = st.slider("Panjang Batang (meter):", 0.1, 2.0, 0.5)
            laju_q = r_p["Konduktivitas Termal (W/m·K)"] * 0.001 * (dt / panjang)
            st.metric("Laju Perpindahan Panas", f"{laju_q:.2f} Watt")
        with c2:
            st.markdown("**Top 8 Material Paling Kaku & Ringan (Rasio E / ρ)**")
            df_kaku = df.copy()
            df_kaku["Rasio Kekakuan Jenis"] = df_kaku["Modulus Young (GPa)"] / df_kaku["Densitas (g/cm³)"]
            top_kaku = df_kaku.sort_values("Rasio Kekakuan Jenis", ascending=False).head(8)
            fig_k = px.bar(top_kaku, x="Rasio Kekakuan Jenis", y="Nama Material", orientation="h", color_discrete_sequence=["#7C2D12"])
            fig_k.update_layout(height=300, yaxis=dict(autorange="reversed"), plot_bgcolor="#FFFFFF", paper_bgcolor="#FAF5EC", font=dict(family="Lora", color="#2B2118"))
            st.plotly_chart(fig_k, width="stretch")

# ==============================================================================
# HALAMAN 6: PANDUAN & ABOUT US (CARA PEMAKAIAN, METODOLOGI, EVALUASI, FOTO & KELOMPOK)
# ==============================================================================
elif menu == "Panduan & About Us":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Tutorial Pemakaian, Dokumentasi Ilmiah Proyek, Evaluasi Model, Galeri Screenshot & Kelompok</div>
        <div class="section-box-sub">Panduan langkah demi langkah, gambaran proyek, pengolahan data, landasan teori, konfigurasi & evaluasi model, dokumentasi foto, serta profil kelompok Fisika B.</div>
    </div>
    """, unsafe_allow_html=True)

    tab_tutorial, tab_metode, tab_eval, tab_foto, tab_about, tab_kamus, tab_kuis, tab_ai = st.tabs([
        "Tutorial Interaktif (Tahap I – VI)",
        "1. Gambaran Proyek, Data & Teori",
        "2. Konfigurasi, Pelatihan & Evaluasi Model",
        "3. Dokumentasi Foto & Screenshot",
        "4. Identitas Kelompok & Lisensi",
        "Kamus Fisika",
        "Kuis",
        "Tanya ATH-Bot"
    ])

    with tab_tutorial:
        st.markdown('<div class="info-banner">Tekan tombol <b>Buka Peragaan Tutorial Interaktif (Tahap I – VI)</b> di bawah ini untuk menjalankan simulasi layar beranimasi langkah demi langkah, atau baca urutan klik tombol di bawahnya.</div>', unsafe_allow_html=True)
        if st.button("Buka Peragaan Tutorial Interaktif (Tahap I – VI)", type="primary"):
            st.session_state.tut_step_idx = 0
            st.session_state.tut_dir = "next"
            tampilkan_popup_tutorial()

        for stp in TUTORIAL_STEPS:
            st.markdown(f"""
            <div class="blue-card">
                <div class="cat-title">{stp['judul']}</div>
                <div class="clue-strip">
                    <b>Urutan Klik Tombol:</b> {stp['aksi_tombol']}
                </div>
                <div class="cat-body">
                    <ul style="margin:0; padding-left:1.25rem;">
                        {''.join([f'<li>{x}</li>' for x in stp['instruksi']])}
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with tab_metode:
        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">1. Gambaran Singkat Mengenai Proyek</div>
            <div class="cat-body">
                Proyek ini membangun sistem laboratorium virtual berbasis web untuk <b>Klasifikasi dan Analisis Material Berdasarkan Sifat Fisis</b>
                menggunakan bahasa pemrograman <b>Python</b> dan kerangka kerja <b>Streamlit</b>. Sistem ini dirancang untuk mengidentifikasi
                <b>200 spesimen material</b> ke dalam <b>10 golongan utama</b> (<i>Logam, Polimer, Keramik, Komposit, Semikonduktor, Elastomer,
                Kaca & Amorf, Biomaterial, Material Magnetik, dan Refraktori</i>) berdasarkan parameter fisis terukur, dilengkapi dengan
                eksplorasi dataset, analisis visual permukaan kamera, dan 4 simulasi eksperimen fisika dasar.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">2. Pengolahan Data (Data Preprocessing)</div>
            <div class="cat-body">
                <ul>
                    <li><b>Kurasi & Pembangkitan 200 Spesimen:</b> Data referensi dikurasi secara seimbang untuk 10 golongan material (masing-masing 20 spesimen) mengacu pada literatur fisika zat padat.</li>
                    <li><b>Pembersihan Data (Data Cleaning):</b> Penanganan nilai kosong menggunakan <code>fillna(0)</code> serta validasi otomatis skema kolom ketika pengguna mengunggah dataset mandiri berformat CSV atau Excel.</li>
                    <li><b>Rekayasa Fitur & Diskritisasi:</b> Mengonversi besaran kontinu konduktivitas listrik dan optik menjadi kategori fisis (<i>Konduktor Baik, Semikonduktor, Isolator</i> serta <i>Transparan, Kilap Logam, Buram</i>).</li>
                    <li><b>Normalisasi Jarak Kemiripan:</b> Pembakuan skala menggunakan simpangan baku pada pencarian 3 spesimen terdekat agar besaran berskala ribuan (Titik Leleh) tidak mendominasi besaran berskala desimal (Indeks Kilap).</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">3. Metode dan Landasan Teori</div>
            <div class="cat-body">
                <ul>
                    <li><b>Densitas (ρ = m/V):</b> Menunjukkan kerapatan susunan atom; logam berat dan refraktori memiliki densitas tinggi, sedangkan polimer dan elastomer ringan.</li>
                    <li><b>Konduktivitas Termal (k) & Listrik (σ):</b> Dijelaskan melalui teori pita energi zat padat; logam memiliki elektron bebas berlimpah (konduktor), sedangkan keramik dan polimer memiliki celah pita lebar (isolator).</li>
                    <li><b>Modulus Young (E = σ<sub>tegangan</sub> / ε<sub>regangan</sub>):</b> Mengukur kekakuan elastis bahan; keramik dan logam memiliki nilai <i>E</i> tinggi, sementara elastomer memiliki nilai <i>E</i> sangat rendah.</li>
                    <li><b>Titik Leleh (T<sub>m</sub>) & Kekerasan Vickers (HV):</b> Merepresentasikan energi ikat antaratom terhadap energi termal serta ketahanan permukaan terhadap deformasi plastis.</li>
                    <li><b>Pembelajaran Mesin Terawasi (Supervised Classification):</b> Memetakan vektor sifat fisis berdimensi enam ke label golongan material menggunakan pohon keputusan berbasis <b>Gini Impurity</b> (<code>Gini(t) = 1 − Σ p<sub>i</sub><sup>2</sup></code>) dan jarak tetangga terdekat.</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">4. Alasan Pemilihan Algoritma</div>
            <div class="cat-body">
                <ul>
                    <li><b>Random Forest Classifier (Model Utama):</b> Dipilih karena menggabungkan 120 pohon keputusan acak (<i>ensemble bagging</i>) sehingga menghasilkan akurasi tinggi, tahan terhadap <i>overfitting</i>, tidak memerlukan penskalaan fitur wajib, serta mampu mengukur tingkat kontribusi setiap parameter fisis (<i>Feature Importance</i>).</li>
                    <li><b>K-Nearest Neighbors / KNN (Model Pembanding):</b> Dipilih sebagai metode pembanding non-parametrik berbasis jarak Euclidean di ruang fitur untuk memvalidasi konsistensi kedekatan properti fisis antar-spesimen.</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with tab_eval:
        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">5. Fitur, Target, dan Konfigurasi Model</div>
            <div class="cat-body">
                <ul>
                    <li><b>Fitur Masukan (X — 6 Parameter Fisis Numerik):</b> <code>Densitas (g/cm³)</code>, <code>Konduktivitas Termal (W/m·K)</code>, <code>Modulus Young (GPa)</code>, <code>Titik Leleh (°C)</code>, <code>Kekerasan (HV)</code>, dan <code>Indeks Kilap</code>.</li>
                    <li><b>Target Keluaran (y — 10 Kelas Golongan):</b> <code>Logam</code>, <code>Polimer</code>, <code>Keramik</code>, <code>Komposit</code>, <code>Semikonduktor</code>, <code>Elastomer</code>, <code>Kaca & Amorf</code>, <code>Biomaterial</code>, <code>Material Magnetik</code>, dan <code>Refraktori</code>.</li>
                    <li><b>Konfigurasi Model:</b> <code>RandomForestClassifier(n_estimators=120, criterion="gini", random_state=42)</code> dan <code>KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2)</code>.</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">6. Tahapan Pelatihan dan Pengujian</div>
            <div class="cat-body">
                <ol>
                    <li><b>Pemisahan Data (Train-Test Split 80% : 20%):</b> Sebanyak 200 spesimen dipisahkan menjadi <b>160 data latih</b> untuk pembentukan aturan model dan <b>40 data uji</b> yang belum pernah dilihat model untuk mengukur generalisasi.</li>
                    <li><b>Pelatihan Model (Model Fitting):</b> Algoritma membangun struktur pemisahan optimal berdasarkan nilai ambang sifat fisis pada data latih.</li>
                    <li><b>Pengujian & Evaluasi Kuantitatif:</b> Model dievaluasi pada 40 data uji menggunakan metrik akurasi keseluruhan, matriks konfusi, serta nilai <i>Precision</i>, <i>Recall</i>, dan <i>F1-Score</i> untuk setiap golongan.</li>
                </ol>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 7. Evaluasi Performa Model")
        fitur_ev = ["Densitas (g/cm³)", "Konduktivitas Termal (W/m·K)", "Modulus Young (GPa)", "Titik Leleh (°C)", "Kekerasan (HV)", "Indeks Kilap"]
        X_ev = df[fitur_ev].fillna(0)
        y_ev = df["Golongan"]
        X_tr, X_te, y_tr, y_te = train_test_split(X_ev, y_ev, test_size=0.2, random_state=42)

        rf_ev = RandomForestClassifier(n_estimators=120, random_state=42).fit(X_tr, y_tr)
        knn_ev = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
        pred_rf = rf_ev.predict(X_te)
        pred_knn = knn_ev.predict(X_te)

        acc_rf = accuracy_score(y_te, pred_rf) * 100
        acc_knn = accuracy_score(y_te, pred_knn) * 100

        m_ev1, m_ev2, m_ev3 = st.columns(3)
        m_ev1.metric("Akurasi Random Forest", f"{acc_rf:.1f}%", "Model Utama (120 Trees)")
        m_ev2.metric("Akurasi KNN (k=5)", f"{acc_knn:.1f}%", "Model Pembanding Jarak")
        m_ev3.metric("Rasio Latih / Uji", "160 / 40", "Split 80% : 20%")

        col_cm, col_rep = st.columns([1.15, 1])
        with col_cm:
            labels_urut = sorted(y_ev.unique())
            cm = confusion_matrix(y_te, pred_rf, labels=labels_urut)
            fig_cm = px.imshow(
                cm,
                x=labels_urut,
                y=labels_urut,
                text_auto=True,
                color_continuous_scale=["#FAF5EC", "#B68F54", "#7C2D12"],
                title="Confusion Matrix — Random Forest (Data Uji 20%)"
            )
            fig_cm.update_layout(
                height=390,
                xaxis_title="Kelas Prediksi",
                yaxis_title="Kelas Aktual",
                paper_bgcolor="#FAF5EC",
                font=dict(family="Lora", color="#2B2118", size=11)
            )
            st.plotly_chart(fig_cm, width="stretch")

        with col_rep:
            rep_dict = classification_report(y_te, pred_rf, output_dict=True, zero_division=0)
            rep_rows = []
            for k_cls in labels_urut:
                if k_cls in rep_dict:
                    rep_rows.append({
                        "Golongan": k_cls,
                        "Precision": round(rep_dict[k_cls]["precision"], 2),
                        "Recall": round(rep_dict[k_cls]["recall"], 2),
                        "F1-Score": round(rep_dict[k_cls]["f1-score"], 2),
                    })
            st.markdown("**Tabel Metrik Evaluasi per Kelas (Random Forest):**")
            st.dataframe(pd.DataFrame(rep_rows), width="stretch", height=345, hide_index=True)

    with tab_foto:
        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">Dokumentasi Foto & Screenshot Pengembangan Sistem</div>
            <div class="cat-body">
                Dokumentasi tangkapan layar proses penulisan kode program, struktur proyek, dan pengujian aplikasi pada lingkungan pengembangan.
            </div>
        </div>
        """, unsafe_allow_html=True)

        os.makedirs("dokumentasi", exist_ok=True)
        kandidat_gambar = []
        prioritas_ss = [
            "Screenshot 2026-12-03 115857.jpg",
            os.path.join("dokumentasi", "Screenshot 2026-12-03 115857.jpg"),
        ]
        for p_img in prioritas_ss:
            if os.path.exists(p_img) and p_img not in kandidat_gambar:
                kandidat_gambar.append(p_img)

        for folder_scan in [".", "dokumentasi"]:
            if os.path.exists(folder_scan):
                for fn in sorted(os.listdir(folder_scan)):
                    if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                        full_path = fn if folder_scan == "." else os.path.join(folder_scan, fn)
                        if os.path.basename(full_path) not in [os.path.basename(x) for x in kandidat_gambar]:
                            kandidat_gambar.append(full_path)

        if kandidat_gambar:
            for idx_g, img_path in enumerate(kandidat_gambar):
                st.markdown(f"**Dokumentasi #{idx_g + 1}: `{os.path.basename(img_path)}`**")
                st.image(Image.open(img_path), caption=f"Dokumentasi Pengembangan Aplikasi — {os.path.basename(img_path)}", width="stretch")
                st.markdown("<hr style='border: 1px dashed #B68F54; margin: 0.9rem 0;'>", unsafe_allow_html=True)
        else:
            st.warning("File `Screenshot 2026-12-03 115857.jpg` belum ditemukan di folder utama repositori. Silakan unggah melalui formulir di bawah atau sertakan di GitHub.")

        with st.form("form_upload_ss"):
            up_files = st.file_uploader("Unggah foto / screenshot dokumentasi tambahan (.jpg / .jpeg / .png):", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
            if st.form_submit_button("Simpan ke Galeri Dokumentasi", type="primary"):
                if up_files:
                    for f_up in up_files:
                        with open(os.path.join("dokumentasi", f_up.name), "wb") as out_f:
                            out_f.write(f_up.getvalue())
                    st.success(f"Berhasil menyimpan {len(up_files)} foto dokumentasi!")
                    st.rerun()

    with tab_about:
        st.markdown("### Identitas Lengkap Anggota Kelompok — Kelas Fisika B")
        cols_about_team = st.columns(3)
        for idx_m, member in enumerate(TEAM_MEMBERS):
            with cols_about_team[idx_m]:
                st.markdown(f"""
                <div class="compare-card" style="min-height: 230px;">
                    <div class="kpi-label">Anggota {idx_m + 1} • {member['kelas']}</div>
                    <div class="cat-title" style="font-size:1.15rem; margin-top:0.2rem;">{member['nama']}</div>
                    <div class="cat-body" style="font-size:0.88rem; margin-bottom:0.4rem;"><b>{member['peran']}</b></div>
                    <div class="cat-body" style="font-size:0.85rem;">{member['kontribusi']}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">Tentang Proyek Klasifikasi Material — Fisika B</div>
            <div class="cat-body">
                Aplikasi ini dikembangkan oleh <b>Azkia Alika Reisyam, Thalita Diana Male, dan Hytalita Dwi Apriliani Efendi (Fisika B)</b>
                untuk membantu mahasiswa dan pelajar memahami pengelompokan material berdasarkan sifat fisis yang terukur secara objektif.<br><br>
                <b>Lisensi & Atribusi Sumber Data (CC BY 4.0):</b><br>
                Seluruh kode dan dataset edukasi ini dibagikan di bawah lisensi terbuka <b>Creative Commons Attribution 4.0 International (CC BY 4.0)</b>.
                Parameter fisis referensi dikurasi dari sumber terbuka dan literatur standar ilmu material:
                <ul>
                    <li><b>Materials Project</b> (Lawrence Berkeley National Laboratory — Lisensi CC BY 4.0)</li>
                    <li><b>NIST Materials Data Repository</b> (National Institute of Standards and Technology — Public Domain)</li>
                    <li><b>MatWeb Material Property Data</b> & <b>ASM Handbook</b> (Referensi pendidikan rekayasa material)</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with tab_kamus:
        st.markdown("""
        - **Densitas (Massa Jenis):** Perbandingan massa benda terhadap volumenya. Air memiliki densitas `1.0 g/cm³`.
        - **Konduktivitas Termal:** Kemampuan suatu bahan menghantarkan energi panas dari suhu tinggi ke suhu rendah.
        - **Konduktivitas Listrik:** Kemampuan suatu bahan mengalirkan arus muatan listrik saat diberi beda potensial.
        - **Modulus Young:** Ukuran tingkat kekakuan suatu bahan saat ditarik atau ditekan secara elastis.
        - **Titik Leleh:** Suhu ketika padatan berubah wujud menjadi cair pada tekanan atmosfer standar.
        - **Kekerasan (HV):** Ketahanan permukaan material terhadap goresan atau lekukan permanen.
        """)

    with tab_kuis:
        s1 = st.selectbox("1. Benda ringan (densitas sekitar 0.95 g/cm³), isolator listrik, dan meleleh pada suhu rendah termasuk golongan...", ["Logam", "Polimer", "Refraktori"])
        s2 = st.selectbox("2. Golongan material yang mampu bertahan pada suhu ekstrem di atas 2500 °C adalah...", ["Elastomer", "Polimer", "Refraktori"])
        s3 = st.selectbox("3. Bahan yang struktur atomnya tidak beraturan (amorf) dan sangat transparan adalah...", ["Kaca & Amorf", "Material Magnetik", "Logam"])
        if st.button("Periksa Jawaban", type="primary"):
            nilai = (1 if s1 == "Polimer" else 0) + (1 if s2 == "Refraktori" else 0) + (1 if s3 == "Kaca & Amorf" else 0)
            st.success(f"Skor Anda: {nilai} dari 3 soal benar.")

    with tab_ai:
        pertanyaan = st.text_input("Tanyakan sesuatu pada ATH-Bot:", placeholder="Contoh: Material apa yang paling ringan? atau Apa perbedaan keramik dan logam?")
        if pertanyaan:
            tanya = pertanyaan.lower()
            if "ringan" in tanya or "densitas" in tanya:
                r_min = df.loc[df["Densitas (g/cm³)"].idxmin()]
                st.info(f"**ATH-Bot:** Material paling ringan di database adalah **{r_min['Nama Material']}** ({r_min['Golongan']}) dengan densitas **{r_min['Densitas (g/cm³)']} g/cm³**.")
            elif "berat" in tanya:
                r_max = df.loc[df["Densitas (g/cm³)"].idxmax()]
                st.info(f"**ATH-Bot:** Material paling padat/berat di database adalah **{r_max['Nama Material']}** ({r_max['Golongan']}) dengan densitas **{r_max['Densitas (g/cm³)']} g/cm³**.")
            elif "leleh" in tanya or "panas" in tanya:
                r_hot = df.loc[df["Titik Leleh (°C)"].idxmax()]
                st.info(f"**ATH-Bot:** Material paling tahan panas di database adalah **{r_hot['Nama Material']}** dengan titik leleh **{r_hot['Titik Leleh (°C)']} °C**.")
            elif "keramik" in tanya and "logam" in tanya:
                st.info("**ATH-Bot:** Logam bersifat ulet dan menghantarkan listrik serta panas dengan sangat baik, sedangkan keramik adalah isolator listrik yang sangat keras dan tahan suhu tinggi tetapi getas.")
            else:
                st.info(f"**ATH-Bot:** Database saat ini memuat **{len(df)} data** dalam **10 golongan material**. Coba tanyakan tentang *material paling ringan*, *material paling tahan panas*, atau *perbedaan keramik dan logam*.")