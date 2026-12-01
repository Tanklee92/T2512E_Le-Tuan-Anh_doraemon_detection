from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier

from xu_ly_anh import CAC_LOAI_DAC_TRUNG, doc_anh, liet_ke_anh

THU_MUC_DU_LIEU = Path(__file__).parent / "du_lieu"
TEP_MO_HINH = Path(__file__).parent / "mo_hinh" / "knn_doraemon.joblib"

duong_dan, nhan = liet_ke_anh(THU_MUC_DU_LIEU)

cac_anh, cac_nhan, cac_duong_dan = [], [], []
for tep, ten in zip(duong_dan, nhan):
    try:
        cac_anh.append(doc_anh(tep))
    except Exception:
        print("Bỏ qua ảnh không đọc được:", tep)
        continue
    cac_nhan.append(ten)
    cac_duong_dan.append(tep)

y = np.array(cac_nhan)
bang_dac_trung = {
    loai: np.array([ham(anh) for anh in cac_anh])
    for loai, ham in CAC_LOAI_DAC_TRUNG.items()
}
for loai, X in bang_dac_trung.items():
    print(f"Đặc trưng '{loai}': {X.shape}")

vi_tri = np.arange(len(y))
vi_tri_train, vi_tri_test = train_test_split(
    vi_tri, test_size=0.2, random_state=42, stratify=y)
y_train, y_test = y[vi_tri_train], y[vi_tri_test]
print("Huấn luyện:", len(vi_tri_train), "ảnh | Kiểm tra:", len(vi_tri_test), "ảnh")

luoi_tham_so = {
    "n_neighbors": [3, 5, 7, 9, 11],
    "weights": ["uniform", "distance"],
}
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

ket_qua_tim_kiem = {}
for loai, X in bang_dac_trung.items():
    tim_kiem = GridSearchCV(KNeighborsClassifier(), luoi_tham_so, cv=kfold, scoring="accuracy")
    tim_kiem.fit(X[vi_tri_train], y_train)
    ket_qua_tim_kiem[loai] = tim_kiem
    print(f"{loai:<9} cấu hình tốt nhất: {tim_kiem.best_params_}, "
          f"độ chính xác (cross-validation): {tim_kiem.best_score_:.3f}")

loai_tot_nhat = max(ket_qua_tim_kiem, key=lambda loai: ket_qua_tim_kiem[loai].best_score_)
mo_hinh = ket_qua_tim_kiem[loai_tot_nhat].best_estimator_
X = bang_dac_trung[loai_tot_nhat]
print("Chọn đặc trưng:", loai_tot_nhat)    

du_doan = mo_hinh.predict(X[vi_tri_test])
print("Độ chính xác trên tập kiểm tra:", round(accuracy_score(y_test, du_doan), 3))
print(classification_report(y_test, du_doan, zero_division=0))

ConfusionMatrixDisplay.from_predictions(y_test, du_doan, cmap="Blues", xticks_rotation=45)
plt.title("Confusion matrix trên tập kiểm tra")
plt.tight_layout()
plt.show()

vi_tri_sai = vi_tri_test[du_doan != y_test]
print("Số ảnh đoán sai:", len(vi_tri_sai), "/", len(vi_tri_test))
if len(vi_tri_sai) > 0:
    so_cot = min(len(vi_tri_sai), 5)
    so_hang = int(np.ceil(len(vi_tri_sai) / so_cot))
    fig, axes = plt.subplots(so_hang, so_cot, figsize=(2.5 * so_cot, 2.8 * so_hang), squeeze=False)
    doan_sai = du_doan[du_doan != y_test]
    for ax, i, doan in zip(axes.flat, vi_tri_sai, doan_sai):
        ax.imshow(cac_anh[i])
        ax.set_title(f"Thật: {y[i]}\nĐoán: {doan}", color="red", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.show()

TEP_MO_HINH.parent.mkdir(exist_ok=True)
goi_mo_hinh = {
    "mo_hinh": mo_hinh,
    "loai_dac_trung": loai_tot_nhat,
    "duong_dan_anh_huan_luyen": [
        cac_duong_dan[i].relative_to(THU_MUC_DU_LIEU).as_posix() for i in vi_tri_train
    ],
}
joblib.dump(goi_mo_hinh, TEP_MO_HINH)
print("Đã lưu mô hình vào:", TEP_MO_HINH)    