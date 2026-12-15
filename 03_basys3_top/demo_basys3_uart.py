import sys
import time
from pathlib import Path
import serial
import serial.tools.list_ports

GOLDEN_CLASSES = [0, 0, 0, 3, 2]
CLASS_NAMES = ["Cat (CAt)", "Deer (dEEr)", "Dog (doG)", "Horse (HorS)"]


def find_basys3_port() -> str:
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        desc = f"{p.description} {p.manufacturer}".lower()
        if "digilent" in desc or "ftdi" in desc or "usb serial" in desc:
            return p.device
    if ports:
        return ports[0].device
    raise RuntimeError("Port COM Basys 3 tidak ditemukan. Pastikan kabel USB terhubung dan SW16 ON.")


def load_mem_as_uint8(mem_path: Path) -> bytes:
    values = []
    for line in mem_path.read_text().splitlines():
        token = line.strip()
        if token and not token.startswith("//"):
            # File .mem berisi int8 [-128..127]; ubah ke uint8 [0..255] via ^ 0x80
            values.append((int(token, 16) ^ 0x80) & 0xFF)
    if len(values) != 3072:
        raise ValueError(f"{mem_path.name} berisi {len(values)} byte (seharusnya 3072 byte).")
    return bytes(values)


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else find_basys3_port()
    base_dir = Path(__file__).resolve().parents[1] / "01_python_model" / "exported_hw_files"

    print(f"Menghubungkan ke Basys 3 pada {port} @ 115200 bps...")
    with serial.Serial(port, baudrate=115200, timeout=1.0) as ser:
        time.sleep(0.2)
        ser.reset_input_buffer()

        for idx in range(5):
            img_path = base_dir / f"test_img_{idx}.mem"
            payload = b"\xAA" + load_mem_as_uint8(img_path)

            t0 = time.perf_counter()
            ser.write(payload)
            ser.flush()

            # Paket respons Basys 3 = 6 byte: [0x55] + [pred_class] + [4 byte cycle_count]
            frame = ser.read(6)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if len(frame) != 6 or frame[0] != 0x55:
                print(f"[Img {idx}] Respons tidak valid ({len(frame)} byte): {frame.hex()}")
                continue

            pred = frame[1]
            cycles = int.from_bytes(frame[2:6], byteorder="big")
            hw_ms = cycles / 100_000.0
            status = "PASS" if pred == GOLDEN_CLASSES[idx] else "MISMATCH"

            print(
                f"Img {idx} | Prediksi HW: {pred} [{CLASS_NAMES[pred]}] | "
                f"Target: {GOLDEN_CLASSES[idx]} [{status}] | "
                f"Cycles: {cycles} ({hw_ms:.3f} ms @100MHz) | Total UART+HW: {elapsed_ms:.1f} ms"
            )


if __name__ == "__main__":
    main()