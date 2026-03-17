import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from datetime import datetime
import os

def generate_report(result, mode, filename=None):
    os.makedirs("reports", exist_ok=True)
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"reports/forensic_report_{timestamp}.pdf"

    with PdfPages(filename) as pdf:

        # -----------------------------
        # Page 1: Summary
        # -----------------------------
        plt.figure(figsize=(8,6))
        plt.axis("off")
        plt.title("🔍 Deepfake Detection Forensic Report", fontsize=16)
        plt.text(0, 0.8, f"Mode: {mode.upper()}", fontsize=12)
        plt.text(0, 0.7, f"Prediction: {result['prediction']}", fontsize=12)
        mlcs = result['mlcs_score']
        plt.text(0, 0.6, f"MLCS Score: {mlcs}", fontsize=12)
        plt.text(0, 0.5, f"MLCS Label: {result['mlcs_label']}", fontsize=12)
        pdf.savefig()
        plt.close()

        # -----------------------------
        # Page 2: MLCS Parameters
        # -----------------------------
        params = result.get("parameters", {})
        plt.figure(figsize=(8,6))
        plt.axis("off")
        plt.title("MLCS Parameter Breakdown", fontsize=14)
        ypos = 0.9
        for k,v in params.items():
            plt.text(0, ypos, f"{k}: {v:.2f}", fontsize=12)
            ypos -= 0.1
        pdf.savefig()
        plt.close()

        # -----------------------------
        # Page 3+: Visualizations
        # -----------------------------
        visual_data = result.get("visual_data", {})

        if mode.lower() == "video":
            fig, axs = plt.subplots(3,2, figsize=(8,8))
            fig.suptitle("Video Evidence Visualizations")

            axs = axs.flatten()
            axs[0].plot(visual_data.get("real_scores", []))
            axs[0].set_title("Neural Net Real Score per Frame")
            axs[1].plot(visual_data.get("laplacian_vals", []))
            axs[1].set_title("Spatial Frame Sharpness")
            axs[2].plot(visual_data.get("temporal_vals", []))
            axs[2].set_title("Temporal Instability")
            axs[3].plot(visual_data.get("edge_vals", []))
            axs[3].set_title("Edge Density")
            axs[4].plot(visual_data.get("illumination_vals", []))
            axs[4].set_title("Illumination Mean")
            axs[5].plot(visual_data.get("face_struct_vals", []))
            axs[5].set_title("Face Structural Consistency")

            pdf.savefig(fig)
            plt.close(fig)

        elif mode.lower() == "audio":
            fig, axs = plt.subplots(2,2, figsize=(8,6))
            fig.suptitle("Audio Evidence Visualizations")

            spec_path = visual_data.get("spectrogram_path")
            if spec_path and os.path.exists(spec_path):
                img = plt.imread(spec_path)
                axs[0,0].imshow(img)
                axs[0,0].set_title("Mel-Spectrogram")
                axs[0,0].axis("off")

            axs[0,1].plot([visual_data.get("spectral_centroid")]*100)
            axs[0,1].set_title("Spectral Centroid")
            axs[1,0].plot([visual_data.get("zero_crossing_rate")]*100)
            axs[1,0].set_title("Zero Crossing Rate")
            axs[1,1].plot([visual_data.get("rms_energy")]*100)
            axs[1,1].set_title("RMS Energy")

            pdf.savefig(fig)
            plt.close(fig)

    return filename
