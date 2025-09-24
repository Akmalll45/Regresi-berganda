from flask import Flask, request
import numpy as np

app = Flask(__name__)

@app.route("/hitung", methods=["POST"])
def hitung():
    # Ambil data dari form Blogger
    x1_list = request.form.getlist("x1[]")
    x2_list = request.form.getlist("x2[]")
    y_list  = request.form.getlist("y[]")

    # Buang data kosong
    data = [(x1, x2, y) for x1, x2, y in zip(x1_list, x2_list, y_list) if x1 and x2 and y]

    if len(data) < 3:  # butuh minimal 3 data biar bisa regresi
        return "<p style='color:red;'>Data tidak cukup untuk regresi (minimal 3 baris terisi).</p>"

    # Konversi ke numpy array
    x1 = np.array([float(d[0]) for d in data])
    x2 = np.array([float(d[1]) for d in data])
    y  = np.array([float(d[2]) for d in data])

    # Buat matriks X (ada kolom 1 untuk intercept)
    X = np.column_stack((np.ones(len(x1)), x1, x2))

    # Hitung koefisien regresi (beta)
    beta = np.linalg.inv(X.T @ X) @ (X.T @ y)

    # Prediksi Y
    y_pred = X @ beta

    # Hitung R-squared
    ss_total = np.sum((y - np.mean(y))**2)
    ss_res   = np.sum((y - y_pred)**2)
    r2 = 1 - (ss_res / ss_total)

    # Format hasil
    hasil = f"""
    <h4>Hasil Analisis Regresi</h4>
    <p><b>Persamaan:</b> Y = {beta[0]:.4f} + {beta[1]:.4f}*X1 + {beta[2]:.4f}*X2</p>
    <p><b>R²:</b> {r2:.4f}</p>
    <h5>Data Asli vs Prediksi:</h5>
    <table border="1" cellpadding="5" style="border-collapse:collapse; text-align:center;">
      <tr><th>No</th><th>X1</th><th>X2</th><th>Y Aktual</th><th>Y Prediksi</th></tr>
    """
    for i, (xi1, xi2, yi, yp) in enumerate(zip(x1, x2, y, y_pred), start=1):
        hasil += f"<tr><td>{i}</td><td>{xi1}</td><td>{xi2}</td><td>{yi}</td><td>{yp:.4f}</td></tr>"
    hasil += "</table>"

    return hasil


if __name__ == "__main__":
    app.run(debug=True)
# Untuk menjalankan aplikasi, simpan sebagai App.py dan jalankan dengan Python.