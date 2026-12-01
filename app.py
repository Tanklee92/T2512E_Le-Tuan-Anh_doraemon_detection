import base64
import io
from pathlib import Path
import joblib
from flask import Flask, render_template_string, request, send_from_directory
from xu_ly_anh import CAC_LOAI_DAC_TRUNG, doc_anh
THU_MUC_DU_LIEU = Path(__file__).parent / "du_lieu"
TEP_MO_HINH = Path(__file__).parent / "mo_hinh" / "knn_doraemon.joblib"
SO_ANH_GIONG_NHAT = 5                                     # số ảnh giống nhất hiển thị làm căn cứ
goi_mo_hinh = joblib.load(TEP_MO_HINH)
mo_hinh = goi_mo_hinh["mo_hinh"]
tao_dac_trung = CAC_LOAI_DAC_TRUNG[goi_mo_hinh["loai_dac_trung"]]
duong_dan_anh_huan_luyen = goi_mo_hinh["duong_dan_anh_huan_luyen"]
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024      # giới hạn ảnh tải lên: 5 MB

def du_doan(anh):
    x = tao_dac_trung(anh).reshape(1, -1)               # 1 ảnh -> bảng 1 dòng
    xac_suat = mo_hinh.predict_proba(x)[0]              # xác suất của từng nhân vật
    thu_tu = xac_suat.argsort()[::-1]                   # sắp xếp từ cao xuống thấp
    bang_xac_suat = [(mo_hinh.classes_[i], round(xac_suat[i] * 100)) for i in thu_tu]

    khoang_cach, vi_tri = mo_hinh.kneighbors(x, n_neighbors=SO_ANH_GIONG_NHAT)   # các ảnh giống nhất
    lang_gieng = []
    for kc, i in zip(khoang_cach[0], vi_tri[0]):
        duong_dan = duong_dan_anh_huan_luyen[i]         # ví dụ: "nobita/12.jpg"
        lang_gieng.append({
            "url": "/du_lieu/" + duong_dan,
            "nhan_vat": duong_dan.split("/")[0],
            "khoang_cach": round(float(kc), 2),
        })

    bo_nho = io.BytesIO()
    anh.save(bo_nho, format="PNG")                      # mã hóa ảnh tải lên để hiển thị lại
    anh_hien_thi = "data:image/png;base64," + base64.b64encode(bo_nho.getvalue()).decode()
    return {
        "nhan_vat": bang_xac_suat[0][0],
        "do_tin_cay": bang_xac_suat[0][1],
        "bang_xac_suat": bang_xac_suat,
        "lang_gieng": lang_gieng,
        "anh": anh_hien_thi,
    }

TRANG = """
<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <title>Nhận diện nhân vật Doraemon</title>
  <style>
    body { font-family: sans-serif; max-width: 760px; margin: 32px auto; padding: 0 16px; }
    .hop { border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin-top: 16px; }
    .loi { color: #b00020; }
    .anh-chinh { max-width: 240px; border-radius: 8px; }
    .lang-gieng { display: flex; gap: 8px; flex-wrap: wrap; }
    .lang-gieng figure { margin: 0; text-align: center; font-size: 13px; }
    .lang-gieng img { width: 110px; height: 110px; object-fit: cover; border-radius: 6px; }
    table { border-collapse: collapse; }
    td { padding: 2px 12px 2px 0; }
  </style>
</head>
<body>
  <h1>Nhận diện nhân vật Doraemon</h1>
  <form method="post" enctype="multipart/form-data">
    <input type="file" name="anh" accept="image/*">
    <button type="submit">Dự đoán</button>
  </form>
  {% if loi %}
    <p class="loi">{{ loi }}</p>
  {% endif %}
  {% if ket_qua %}
    <div class="hop">
      <img class="anh-chinh" src="{{ ket_qua.anh }}" alt="Ảnh tải lên">
      <h2>Kết quả: {{ ket_qua.nhan_vat }} ({{ ket_qua.do_tin_cay }}%)</h2>
      <table>
        {% for ten, phan_tram in ket_qua.bang_xac_suat %}
          <tr><td>{{ ten }}</td><td>{{ phan_tram }}%</td></tr>
        {% endfor %}
      </table>
    </div>
    <div class="hop">
      <h3>Các ảnh giống nhất trong dữ liệu huấn luyện</h3>
      <div class="lang-gieng">
        {% for lg in ket_qua.lang_gieng %}
          <figure>
            <img src="{{ lg.url }}" alt="{{ lg.nhan_vat }}">
            <figcaption>{{ lg.nhan_vat }}<br>khoảng cách {{ lg.khoang_cach }}</figcaption>
          </figure>
        {% endfor %}
      </div>
    </div>
  {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def trang_chu():
    ket_qua, loi = None, None
    if request.method == "POST":
        tep = request.files.get("anh")
        if tep is None or tep.filename == "":
            loi = "Chưa chọn ảnh."
        else:
            try:
                anh = doc_anh(tep.stream)
            except Exception:
                loi = "Tệp tải lên không phải là ảnh hợp lệ."
            else:
                ket_qua = du_doan(anh)
    return render_template_string(TRANG, ket_qua=ket_qua, loi=loi)

@app.route("/du_lieu/<path:ten_tep>")
def anh_du_lieu(ten_tep):
    return send_from_directory(THU_MUC_DU_LIEU, ten_tep)

if __name__ == "__main__":
    app.run(debug=True)