"""Filter citra untuk pra-pemrosesan frame webcam (sebelum deteksi tangan).

Semua fungsi menerima dan mengembalikan frame BGR (numpy uint8).
"""
import cv2
import numpy as np


def gamma_correct(frame, gamma=1.5):
    """Koreksi gamma (gamma > 1 = mencerahkan). Memakai lookup table."""
    inv = 1.0 / gamma
    lut = np.array([(i / 255.0) ** inv * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(frame, lut)


def denoise(frame, d=7, sigma_color=50, sigma_space=50):
    """Bilateral filter: mengurangi noise tetapi menjaga tepi tangan."""
    return cv2.bilateralFilter(frame, d, sigma_color, sigma_space)


def gaussian_blur(frame, ksize=5):
    """Gaussian blur (low-pass), ksize harus ganjil."""
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)


def sharpen(frame, amount=1.0, ksize=5):
    """Unsharp mask: menajamkan tepi jari."""
    blur = cv2.GaussianBlur(frame, (ksize, ksize), 0)
    return cv2.addWeighted(frame, 1 + amount, blur, -amount, 0)


class FilterChain:
    """Rantai filter yang bisa di-toggle dari keyboard.

    Tombol: g = gamma, b = bilateral denoise, s = sharpen
    """
    def __init__(self):
        self.use_gamma = False
        self.use_denoise = False
        self.use_sharpen = False

    def handle_key(self, key):
        if key == ord("g"):
            self.use_gamma = not self.use_gamma
        elif key == ord("b"):
            self.use_denoise = not self.use_denoise
        elif key == ord("s"):
            self.use_sharpen = not self.use_sharpen

    def apply(self, frame):
        if self.use_denoise:
            frame = denoise(frame)
        if self.use_gamma:
            frame = gamma_correct(frame)
        if self.use_sharpen:
            frame = sharpen(frame)
        return frame

    def status(self):
        return (f"Gamma:{'ON' if self.use_gamma else 'off'}  "
                f"Denoise:{'ON' if self.use_denoise else 'off'}  "
                f"Sharpen:{'ON' if self.use_sharpen else 'off'}")
