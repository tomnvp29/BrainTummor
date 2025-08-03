import os
import glob
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.colors
import scipy.signal
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from collections import Counter

DATASET_PATH = r"C:\Python\MRI"
SIZE = 224

# ============================= DHE & build_is_hist =============================
def build_is_hist(img):
    hei, wid, ch = img.shape
    Img = np.zeros((hei + 4, wid + 4, ch))
    for i in range(ch):
        Img[:, :, i] = np.pad(img[:, :, i], pad_width=(2, 2), mode='edge')
    hsv = matplotlib.colors.rgb_to_hsv(Img)
    hsv[:, :, 0] *= 255
    hsv[:, :, 1] *= 255
    hsv[hsv > 255] = 255
    hsv[hsv < 0] = 0
    hsv = hsv.astype(np.uint8).astype(np.float64)
    fh = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    fv = fh.T

    H, S, I = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    dIh = scipy.signal.convolve2d(I, np.rot90(fh, 2), mode='same')
    dIv = scipy.signal.convolve2d(I, np.rot90(fv, 2), mode='same')
    dI = np.sqrt(dIh ** 2 + dIv ** 2).astype(np.uint32)
    di = dI[2:hei + 2, 2:wid + 2]

    dSh = scipy.signal.convolve2d(S, np.rot90(fh, 2), mode='same')
    dSv = scipy.signal.convolve2d(S, np.rot90(fv, 2), mode='same')
    dS = np.sqrt(dSh ** 2 + dSv ** 2).astype(np.uint32)
    ds = dS[2:hei + 2, 2:wid + 2]

    h, s, i = H[2:hei + 2, 2:wid + 2], S[2:hei + 2, 2:wid + 2], I[2:hei + 2, 2:wid + 2].astype(np.uint8)
    rho = np.abs(np.corrcoef(I.flatten(), S.flatten())[0, 1]) * ds
    rho[np.isnan(rho)] = 0
    rd = (rho).astype(np.uint32)
    Hist_I = np.zeros((256, 1))
    Hist_S = np.zeros((256, 1))

    for n in range(0, 255):
        temp = np.zeros(di.shape)
        temp[i == n] = di[i == n]
        Hist_I[n + 1] = np.sum(temp)
        temp[i == n] = rd[i == n]
        Hist_S[n + 1] = np.sum(temp)

    return Hist_I, Hist_S

def dhe(img, alpha=0.5):
    hist_i, hist_s = build_is_hist(img)
    hist_c = alpha * hist_s + (1 - alpha) * hist_i
    hist_sum = np.sum(hist_c)
    hist_cum = hist_c.cumsum(axis=0)

    hsv = matplotlib.colors.rgb_to_hsv(img)
    h, s, i = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2].astype(np.uint8)
    c = hist_cum / hist_sum
    s_r = (c * 255)
    i_s = np.zeros(i.shape)
    for n in range(0, 255):
        i_s[i == n] = s_r[n + 1] / 255.0
    i_s[i == 255] = 1
    hsi_o = np.stack((h, s, i_s), axis=2)
    result = matplotlib.colors.hsv_to_rgb(hsi_o)
    return (result * 255).clip(0, 255).astype(np.uint8)

# ============================= Load và xử lý ảnh =============================
def load_and_preprocess(folder, show_samples=False):
    images, dhe_imgs, labels = [], [], []
    class_samples = {}  # Dictionary để lưu mẫu ảnh theo lớp

    for directory_path in glob.glob(os.path.join(folder, "*")):
        label = os.path.basename(directory_path)
        print(f"Đang xử lý lớp: {label}")
        class_samples[label] = []  # Khởi tạo danh sách mẫu cho lớp

        for img_path in glob.glob(os.path.join(directory_path, "*.jpg")):
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (SIZE, SIZE))
            result_dhe = dhe(img)
            lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab_img)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            processed_img = cv2.merge((clahe.apply(l), a, b))
            processed_img = cv2.cvtColor(processed_img, cv2.COLOR_LAB2BGR)

            images.append(processed_img)
            dhe_imgs.append(result_dhe)
            labels.append(label)

            # Lưu tối đa 5 mẫu mỗi lớp
            if len(class_samples[label]) < 5:
                class_samples[label].append((img, result_dhe, processed_img))

    # Hiển thị 5 mẫu cho mỗi lớp nếu show_samples=True
    if show_samples:
        for label, samples in class_samples.items():
            num_samples = len(samples)
            print(f"Hiển thị {num_samples} mẫu cho lớp {label}")
            fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
            if num_samples == 1:
                axes = [axes]  # Đảm bảo axes là danh sách 2D ngay cả khi chỉ có 1 mẫu

            for i, (img, dhe_img, clahe_img) in enumerate(samples):
                # Chuyển đổi BGR sang RGB để hiển thị
                axes[i][0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                axes[i][0].set_title("Ảnh gốc")
                axes[i][1].imshow(cv2.cvtColor(dhe_img, cv2.COLOR_BGR2RGB))
                axes[i][1].set_title("DHE")
                axes[i][2].imshow(cv2.cvtColor(clahe_img, cv2.COLOR_BGR2RGB))
                axes[i][2].set_title("CLAHE + LAB")
                for ax in axes[i]:
                    ax.axis("off")
            plt.suptitle(f"Lớp: {label}")
            plt.tight_layout()
            plt.show()

    return np.array(dhe_imgs), np.array(labels), labels

x_train_all, y_train_all, raw_labels_train = load_and_preprocess(os.path.join(DATASET_PATH, "Training"), show_samples=True)
x_test, y_test, raw_labels_test = load_and_preprocess(os.path.join(DATASET_PATH, "Testing"), show_samples=True)

# ============================= Biểu đồ phân phối =============================
def plot_distribution(labels, title):
    counts = Counter(labels)
    plt.figure(figsize=(6, 4))
    plt.bar(counts.keys(), counts.values(), color='skyblue')
    plt.title(title)
    plt.xlabel("Lớp")
    plt.ylabel("Số lượng ảnh")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

plot_distribution(raw_labels_train, "Phân bố ảnh Training")
plot_distribution(raw_labels_test, "Phân bố ảnh Testing")

# Encode nhãn
le = preprocessing.LabelEncoder()
le.fit(np.concatenate([y_train_all, y_test]))
y_train_all = le.transform(y_train_all)
y_test = le.transform(y_test)

# Tách validation
x_train, x_val, y_train, y_val = train_test_split(x_train_all, y_train_all, test_size=0.2, random_state=20)

# Hiển thị số lượng ảnh trong tập train, validation và test
print(f"Số lượng ảnh trong tập Training: {len(x_train)}")
print(f"Số lượng ảnh trong tập Validation: {len(x_val)}")
print(f"Số lượng ảnh trong tập Test: {len(x_test)}")

# Lưu lại
np.savez("processed_data.npz", x_train=x_train, x_val=x_val, x_test=x_test,
         y_train=y_train, y_val=y_val, y_test=y_test, label_classes=le.classes_)
print("✅ Đã lưu file processed_data.npz")