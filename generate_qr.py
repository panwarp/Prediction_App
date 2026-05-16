"""Regenerate the QR code after you have the real Streamlit / HF Spaces URL."""
import qrcode, sys
url = sys.argv[1] if len(sys.argv) > 1 else "https://stick-slip-predictor.streamlit.app/"
img = qrcode.make(url, box_size=14, border=2)
img.save("StickSlip_QR.png")
print("QR for", url, "→ StickSlip_QR.png")
