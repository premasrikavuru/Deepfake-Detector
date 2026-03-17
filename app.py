import streamlit as st
import tempfile
from test_audio_logic import analyze_audio
from test_video_logic import analyze_video
from fpdf import FPDF
import matplotlib.pyplot as plt
import os
import numpy as np
import librosa

st.set_page_config(page_title="Deepfake Detector", layout="centered")
st.title("🔍 Deepfake Detection Dashboard")

# -------------------------------
# Mode Selection
# -------------------------------
mode = st.radio("Select Input Type:", ["Audio", "Video"])

# -------------------------------
# File Upload
# -------------------------------
if mode == "Audio":
    uploaded_file = st.file_uploader("Upload Audio File", type=["wav", "mp3"])
else:
    uploaded_file = st.file_uploader("Upload Video File", type=["mp4", "avi", "mov"])

# -------------------------------
# Analyze Button
# -------------------------------
if uploaded_file is not None:
    if st.button("Analyze"):
        with st.spinner("Analyzing... Please wait..."):
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                tmp_file.write(uploaded_file.read())
                temp_path = tmp_file.name

            # Run model
            if mode == "Audio":
                result = analyze_audio(temp_path)
            else:
                result = analyze_video(temp_path)

        # -------------------------------
        # Prediction & Confidence
        # -------------------------------
        st.subheader("Prediction Result")
        prediction = result["prediction"]
        if prediction.upper() == "REAL":
            st.success(f"Prediction: {prediction}")
        else:
            st.error(f"Prediction: {prediction}")

        st.write("### Confidence Scores")
        st.write(f"Real Probability: {result.get('real_probability', 0):.2f}")
        st.write(f"Fake Probability: {result.get('fake_probability', 0):.2f}")

        # MLCS scores
        st.write(f"MLCS Score: {result['mlcs_score']:.2f}")
        st.write(f"MLCS-Based Prediction: {result['mlcs_label']}")

        # -------------------------------
        # PDF Forensic Report Generation
        # -------------------------------
        pdf_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        pdf_path = pdf_file.name
        pdf_file.close()

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, "Deepfake Forensic Report", ln=True, align="C")
        pdf.ln(5)

        pdf.set_font("Arial", "", 12)
        pdf.cell(0, 10, f"Input Type: {mode}", ln=True)
        pdf.cell(0, 10, f"Prediction: {prediction}", ln=True)
        pdf.cell(0, 10, f"MLCS Score: {result['mlcs_score']:.2f}", ln=True)
        pdf.ln(5)

        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "MLCS Parameter Breakdown:", ln=True)
        pdf.set_font("Arial", "", 12)
        for param, score in result["parameters"].items():
            pdf.cell(0, 8, f"{param}: {score:.2f}", ln=True)
        pdf.cell(0, 10, f"Prediction (Based on MLCS Score): {result['mlcs_label']}", ln=True)

        # -------------------------------
        # Evidence Visualizations
        # -------------------------------
        pdf.add_page()
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Evidence Panel Visualizations", ln=True)

        fig_count = 1
        if mode == "Audio":
            visual_data = result["visual_data"]

            # -------------------------------
            # Mel-Spectrogram (horizontal rectangle)
            # -------------------------------
            pdf.cell(0, 8, "Mel-Spectrogram", ln=True)

            # Create a new horizontal rectangular plot from the original audio
            y, sr = librosa.load(temp_path, duration=5)
            spec = librosa.feature.melspectrogram(y=y, sr=sr)
            spec_db = librosa.power_to_db(spec, ref=np.max)

            # Save a horizontal rectangular figure
            tmp_spec_path = tempfile.mktemp(suffix=".png")
            plt.figure(figsize=(8,4))  # rectangle horizontally
            plt.axis("off")
            plt.imshow(spec_db, aspect='auto', origin='lower', cmap='magma')
            plt.tight_layout()
            plt.savefig(tmp_spec_path, bbox_inches='tight', pad_inches=0)
            plt.close()
            pdf.image(tmp_spec_path, x=15, w=180)
            os.remove(tmp_spec_path)
            pdf.ln(5)

            # -------------------------------
            # Per-frame plots (unchanged)
            # -------------------------------
            plots = {
                "Spectral Centroid Over Time": visual_data["spectral_centroid"],
                "Zero Crossing Rate Over Time": visual_data["zero_crossing_rate"],
                "RMS Energy Over Time": visual_data["rms_energy"],
                "MFCC Variability Over Time": visual_data["mfcc_variability"]
            }

            for title, data in plots.items():
                plt.figure(figsize=(6,3))
                plt.plot(data, color='royalblue')
                plt.title(title)
                plt.xlabel("Frames")
                plt.ylabel("Value")
                plt.tight_layout()

                tmp_plot_path = tempfile.mktemp(suffix=".png")
                plt.savefig(tmp_plot_path)
                plt.close()
                pdf.image(tmp_plot_path, x=15, w=180)
                os.remove(tmp_plot_path)

        else:
            # For each video MLCS parameter
            visual_data = result["visual_data"]
            for title, data in visual_data.items():
                plt.figure(figsize=(6,3))
                plt.plot(data, color='crimson')
                plt.title(title.replace("_"," ").title())
                plt.xlabel("Frame")
                plt.ylabel("Score")
                plt.tight_layout()

                tmp_plot_path = tempfile.mktemp(suffix=".png")
                plt.savefig(tmp_plot_path)
                plt.close()
                pdf.image(tmp_plot_path, x=15, w=180)
                os.remove(tmp_plot_path)

        pdf.output(pdf_path)

        st.success("Forensic PDF Report Generated")
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="📄 Download Forensic Report PDF",
                data=f,
                file_name="forensic_report.pdf",
                mime="application/pdf"
            )
