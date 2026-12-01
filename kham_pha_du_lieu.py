from pathlib import Path

import matplotlib.pyplot as plt

from xu_ly_anh import doc_anh, liet_ke_anh

THU_MUC_DU_LIEU = Path(__file__).parent / "du_lieu"

duong_dan, nhan = liet_ke_anh(THU_MUC_DU_LIEU)
cac_nhan_vat = sorted(set(nhan))

print("Tổng số ảnh:", len(duong_dan))
for nhan_vat in cac_nhan_vat:
    print(f"  {nhan_vat:<10} {nhan.count(nhan_vat)} ảnh")

kich_thuoc = []
anh_loi = []
for tep in duong_dan:
    try:
        kich_thuoc.append(doc_anh(tep).size)        # (rộng, cao)
    except Exception:
        anh_loi.append(tep)

rong = [r for r, c in kich_thuoc]
cao = [c for r, c in kich_thuoc]
print("Chiều rộng nhỏ nhất / lớn nhất:", min(rong), "/", max(rong))
print("Chiều cao nhỏ nhất / lớn nhất :", min(cao), "/", max(cao))
print("Số ảnh không đọc được:", len(anh_loi))
for tep in anh_loi:
    print("  ", tep)

SO_ANH_MOI_NHAN_VAT = 5
fig, axes = plt.subplots(len(cac_nhan_vat), SO_ANH_MOI_NHAN_VAT,
                         figsize=(2 * SO_ANH_MOI_NHAN_VAT, 2 * len(cac_nhan_vat)))
for hang, nhan_vat in enumerate(cac_nhan_vat):
    tep_cua_nhan_vat = [p for p, n in zip(duong_dan, nhan) if n == nhan_vat]
    for cot in range(SO_ANH_MOI_NHAN_VAT):
        ax = axes[hang, cot]
        if cot < len(tep_cua_nhan_vat):
            ax.imshow(doc_anh(tep_cua_nhan_vat[cot]))
        if cot == 0:
            ax.set_title(nhan_vat, loc="left")
        ax.axis("off")
plt.tight_layout()
plt.show()    
