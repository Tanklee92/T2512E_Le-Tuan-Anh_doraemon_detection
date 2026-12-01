from pathlib import Path

import numpy as np
from PIL import Image

KICH_THUOC_DIEM_ANH = (32, 32)        # kích thước ảnh khi tạo đặc trưng điểm ảnh
KICH_THUOC_MAU_SAC = (64, 64)         # kích thước ảnh khi đếm màu
SO_MUC_MAU = 4                        # mỗi kênh màu (đỏ, xanh lá, xanh dương) chia thành 4 mức
DUOI_ANH_HOP_LE = {".jpg", ".jpeg", ".png"}

def doc_anh(nguon):
    """Đọc một ảnh từ đường dẫn hoặc từ tệp tải lên, luôn trả về ảnh 3 kênh màu RGB."""
    return Image.open(nguon).convert("RGB")

# def dac_trung_diem_anh(anh):
#     """Cách 1: thu nhỏ ảnh về 32 x 32, mỗi điểm ảnh có 3 giá trị màu -> 3.072 con số."""
#     anh_nho = anh.resize(KICH_THUOC_DIEM_ANH)
#     mang = np.asarray(anh_nho, dtype=np.float32) / 255      # đưa giá trị 0–255 về 0–1
#     return mang.ravel()                                     # trải phẳng thành một dãy số

def dac_trung_mau_sac(anh):
    """Cách 2: đếm tỷ lệ điểm ảnh thuộc từng ô màu (4 x 4 x 4 = 64 ô màu) -> 64 con số."""
    anh_nho = anh.resize(KICH_THUOC_MAU_SAC)
    mang = np.asarray(anh_nho)                              # kích thước (64, 64, 3), giá trị 0–255
    muc = mang // (256 // SO_MUC_MAU)                       # mỗi kênh màu: 0, 1, 2 hoặc 3
    so_o_mau = (muc[:, :, 0] * SO_MUC_MAU * SO_MUC_MAU     # ghép 3 mức thành số thứ tự ô màu 0–63
                + muc[:, :, 1] * SO_MUC_MAU
                + muc[:, :, 2])
    dem = np.bincount(so_o_mau.ravel(), minlength=SO_MUC_MAU ** 3)
    return dem / dem.sum()                                  # đổi số đếm thành tỷ lệ, tổng bằng 1

CAC_LOAI_DAC_TRUNG = {
    "mau_sac": dac_trung_mau_sac,
}

def liet_ke_anh(thu_muc_du_lieu):
    """Duyệt thư mục dữ liệu: mỗi thư mục con là một nhân vật, trả về danh sách đường dẫn ảnh và nhãn."""
    duong_dan, nhan = [], []
    for thu_muc_con in sorted(Path(thu_muc_du_lieu).iterdir()):
        if not thu_muc_con.is_dir():
            continue
        for tep in sorted(thu_muc_con.iterdir()):
            if tep.suffix.lower() in DUOI_ANH_HOP_LE:
                duong_dan.append(tep)
                nhan.append(thu_muc_con.name)       # tên thư mục chính là nhãn
    return duong_dan, nhan