import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms

# ==============================================================================
# 1. KONFIGURASI DATASET (4 KELAS WAJIB: CAT, DEER, DOG, HORSE)
# ==============================================================================
# Indeks kelas asli di CIFAR-10: 3=cat, 4=deer, 5=dog, 7=horse
TARGET_CLASSES = [3, 4, 5, 7]
CLASS_NAMES = ["cat", "deer", "dog", "horse"]
CLASS_MAP = {orig_idx: new_idx for new_idx, orig_idx in enumerate(TARGET_CLASSES)}

BATCH_SIZE = 64
EPOCHS = 25
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = "exported_hw_files"
os.makedirs(OUT_DIR, exist_ok=True)

def filter_4_classes(dataset):
    indices = [i for i, (_, label) in enumerate(dataset) if label in CLASS_MAP]
    return Subset(dataset, indices)

class RemappedDataset(torch.utils.data.Dataset):
    def __init__(self, subset):
        self.subset = subset
    def __len__(self):
        return len(self.subset)
    def __getitem__(self, idx):
        img, label = self.subset[idx]
        return img, CLASS_MAP[label]

transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: (x * 255.0 - 128.0) / 128.0)
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: (x * 255.0 - 128.0) / 128.0)
])

print("Mengunduh & memfilter dataset CIFAR-10 (4 kelas)...")
raw_train = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
raw_test = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)

train_loader = DataLoader(RemappedDataset(filter_4_classes(raw_train)), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(RemappedDataset(filter_4_classes(raw_test)), batch_size=BATCH_SIZE, shuffle=False)

# ==============================================================================
# 2. ARSITEKTUR CNN RINGAN (HEMAT DSP & BRAM UNTUK XC7S25CSGA225-1)
# ==============================================================================
class CompactCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(16)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(16, 24, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(24)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(24 * 4 * 4, 32)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(32, 4)

    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return x

model = CompactCNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

print(f"Mulai training di {DEVICE} selama {EPOCHS} epoch...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
    scheduler.step()

    if epoch % 5 == 0 or epoch == EPOCHS:
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        print(f"Epoch {epoch:02d}/{EPOCHS} | Akurasi Validasi FP32: {100.0 * correct / total:.2f}%")

# ==============================================================================
# 3. BATCHNORM FOLDING & KUANTISASI FIXED-POINT INT8
# ==============================================================================
def fold_conv_bn(conv, bn):
    w = conv.weight.detach().cpu().numpy()
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    eps = bn.eps

    scale = gamma / np.sqrt(var + eps)
    w_folded = w * scale.reshape(-1, 1, 1, 1)
    b_folded = (0.0 - mean) * scale + beta
    return w_folded, b_folded

model.eval()
w1_f, b1_f = fold_conv_bn(model.conv1, model.bn1)
w2_f, b2_f = fold_conv_bn(model.conv2, model.bn2)
w3_f, b3_f = fold_conv_bn(model.conv3, model.bn3)
w4_f, b4_f = model.fc1.weight.detach().cpu().numpy(), model.fc1.bias.detach().cpu().numpy()
w5_f, b5_f = model.fc2.weight.detach().cpu().numpy(), model.fc2.bias.detach().cpu().numpy()

def quantize_layer(w_float, b_float, frac_in, frac_out):
    max_w = np.max(np.abs(w_float)) + 1e-8
    frac_w = int(np.floor(np.log2(127.0 / max_w)))
    frac_w = max(1, min(frac_w, 10))
    w_q = np.clip(np.round(w_float * (2 ** frac_w)), -128, 127).astype(np.int8)
    b_q = np.round(b_float * (2 ** (frac_in + frac_w))).astype(np.int32)
    shift = (frac_in + frac_w) - frac_out
    return w_q, b_q, frac_w, shift

w1_q, b1_q, fw1, sh1 = quantize_layer(w1_f, b1_f, frac_in=7, frac_out=5)
w2_q, b2_q, fw2, sh2 = quantize_layer(w2_f, b2_f, frac_in=5, frac_out=4)
w3_q, b3_q, fw3, sh3 = quantize_layer(w3_f, b3_f, frac_in=4, frac_out=4)
w4_q, b4_q, fw4, sh4 = quantize_layer(w4_f, b4_f, frac_in=4, frac_out=4)
w5_q, b5_q, fw5, sh5 = quantize_layer(w5_f, b5_f, frac_in=4, frac_out=4)

print("\nParameter Shift Hardware (Catat untuk modul Verilog):")
print(f"Layer 1 (Conv1): frac_w={fw1}, right_shift={sh1}")
print(f"Layer 2 (Conv2): frac_w={fw2}, right_shift={sh2}")
print(f"Layer 3 (Conv3): frac_w={fw3}, right_shift={sh3}")
print(f"Layer 4 (FC1)  : frac_w={fw4}, right_shift={sh4}")
print(f"Layer 5 (FC2)  : frac_w={fw5}, right_shift={sh5}")

# ==============================================================================
# 4. GOLDEN MODEL BIT-ACCURATE (ARITMETIKA INTEGER PERSIS HARDWARE RTL)
# ==============================================================================
def hw_conv2d_relu_pool(x_int8, w_int8, b_int32, shift):
    Cin, H, W = x_int8.shape
    Cout = w_int8.shape[0]
    padded = np.pad(x_int8.astype(np.int32), ((0, 0), (1, 1), (1, 1)), mode="constant")
    conv_out = np.zeros((Cout, H, W), dtype=np.int8)

    for co in range(Cout):
        for r in range(H):
            for c in range(W):
                patch = padded[:, r:r+3, c:c+3]
                acc = int(np.sum(patch * w_int8[co].astype(np.int32))) + int(b_int32[co])
                val = (acc >> shift) if shift >= 0 else (acc << (-shift))
                val = max(0, min(127, val))
                conv_out[co, r, c] = val

    pool_out = conv_out.reshape(Cout, H // 2, 2, W // 2, 2).max(axis=(2, 4))
    return pool_out

def hw_fc(x_int8, w_int8, b_int32, shift, apply_relu=True):
    acc = np.dot(w_int8.astype(np.int32), x_int8.astype(np.int32)) + b_int32
    val = (acc >> shift) if shift >= 0 else (acc << (-shift))
    if apply_relu:
        val = np.clip(val, 0, 127)
    else:
        val = np.clip(val, -128, 127)
    return val.astype(np.int8)

def golden_inference(img_int8):
    a1 = hw_conv2d_relu_pool(img_int8, w1_q, b1_q, sh1)
    a2 = hw_conv2d_relu_pool(a1, w2_q, b2_q, sh2)
    a3 = hw_conv2d_relu_pool(a2, w3_q, b3_q, sh3)
    flat = a3.flatten()
    a4 = hw_fc(flat, w4_q, b4_q, sh4, apply_relu=True)
    logits = hw_fc(a4, w5_q, b5_q, sh5, apply_relu=False)
    return logits, int(np.argmax(logits))

print("\nMenguji akurasi Golden Model INT8 (simulasi aritmetika hardware)...")
test_subset = RemappedDataset(filter_4_classes(raw_test))
correct_q = 0
N_EVAL = 400
for i in range(N_EVAL):
    img_t, label = test_subset[i]
    img_int8 = np.clip(np.round(img_t.numpy() * 128.0), -128, 127).astype(np.int8)
    _, pred = golden_inference(img_int8)
    if pred == label:
        correct_q += 1
print(f"Akurasi Golden Model INT8 ({N_EVAL} sampel): {100.0 * correct_q / N_EVAL:.2f}%")

# ==============================================================================
# 5. EKSPOR BOBOT KE FILE .MEM & VEKTOR TESTBENCH
# ==============================================================================
def save_mem_int8(filename, array_int8):
    with open(os.path.join(OUT_DIR, filename), "w") as f:
        for val in array_int8.flatten():
            f.write(f"{int(val) & 0xFF:02x}\n")

def save_mem_int32(filename, array_int32):
    with open(os.path.join(OUT_DIR, filename), "w") as f:
        for val in array_int32.flatten():
            f.write(f"{int(val) & 0xFFFFFFFF:08x}\n")

save_mem_int8("w1.mem", w1_q)
save_mem_int32("b1.mem", b1_q)
save_mem_int8("w2.mem", w2_q)
save_mem_int32("b2.mem", b2_q)
save_mem_int8("w3.mem", w3_q)
save_mem_int32("b3.mem", b3_q)
save_mem_int8("w4.mem", w4_q)
save_mem_int32("b4.mem", b4_q)
save_mem_int8("w5.mem", w5_q)
save_mem_int32("b5.mem", b5_q)

with open(os.path.join(OUT_DIR, "golden_expected.txt"), "w") as f_log:
    for idx in range(10):
        img_t, label = test_subset[idx]
        img_int8 = np.clip(np.round(img_t.numpy() * 128.0), -128, 127).astype(np.int8)
        save_mem_int8(f"test_img_{idx}.mem", img_int8)
        logits, pred = golden_inference(img_int8)
        f_log.write(f"Img {idx}: True={CLASS_NAMES[label]} ({label}) | Pred={CLASS_NAMES[pred]} ({pred}) | Logits={logits.tolist()}\n")

print(f"\nSelesai! Semua file .mem dan golden_expected.txt tersimpan di folder '{OUT_DIR}/'.")