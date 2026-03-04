import requests
import time
import os

app_url = "http://127.0.0.1:5000"
file_path = r"d:\Data Analytics project\Customer Churn + Revenue Impact\telco.csv"

if not os.path.exists(file_path):
    print("Dataset not found at", file_path)
    exit(1)

session = requests.Session()

print("Uploading dataset...")
with open(file_path, 'rb') as f:
    files = {'file': f}
    req = session.post(f"{app_url}/", files=files, allow_redirects=True)

print("Upload status:", req.status_code)
if "dashboard" not in req.url:
    print("Redirected to:", req.url)
    print("Response text snippet:", req.text[:500])

print("Requesting PDF...")
pdf_req = session.get(f"{app_url}/generate-summary", allow_redirects=True)

print("PDF status:", pdf_req.status_code)
if pdf_req.status_code == 200:
    out_path = "test_report.pdf"
    with open(out_path, 'wb') as f:
        f.write(pdf_req.content)
    print(f"Saved to {out_path}")
else:
    print("Failed to get PDF")
    print(pdf_req.text)
