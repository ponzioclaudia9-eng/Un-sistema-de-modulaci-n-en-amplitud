import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

# -----------------------------
# 1. Parámetros
# -----------------------------
fs = 1000  # Frecuencia de muestreo
t = np.linspace(0, 1, fs)

fm = 5   # Frecuencia del mensaje
fc = 50  # Frecuencia de la portadora

A_m = 1  # Amplitud del mensaje
A_c = 1  # Amplitud de la portadora

# -----------------------------
# 2. Señal de mensaje
# -----------------------------
mensaje = A_m * np.sin(2 * np.pi * fm * t)

# -----------------------------
# 3. Señal portadora
# -----------------------------
portadora = A_c * np.sin(2 * np.pi * fc * t)

# -----------------------------
# 4. Modulación AM
# -----------------------------
senal_modulada = (1 + mensaje) * portadora

# -----------------------------
# 5. Ruido
# -----------------------------
ruido = np.random.normal(0, 0.3, len(t))
senal_ruido = senal_modulada + ruido

# -----------------------------
# 6. Atenuación (extra)
# -----------------------------
senal_atenuada = senal_modulada * 0.5

# -----------------------------
# 7. Función FFT
# -----------------------------
def calcular_fft(senal):
    N = len(senal)
    yf = fft(senal)
    xf = fftfreq(N, 1/fs)
    return xf, np.abs(yf)

# -----------------------------
# 8. Gráficas
# -----------------------------
plt.figure(figsize=(12, 10))

# Señal mensaje
plt.subplot(3, 2, 1)
plt.plot(t, mensaje)
plt.title("Señal de Mensaje")

# Señal portadora
plt.subplot(3, 2, 2)
plt.plot(t, portadora)
plt.title("Señal Portadora")

# Señal AM
plt.subplot(3, 2, 3)
plt.plot(t, senal_modulada)
plt.title("Señal Modulada (AM)")

# Señal con ruido
plt.subplot(3, 2, 4)
plt.plot(t, senal_ruido)
plt.title("Señal con Ruido")

# FFT señal AM
xf, yf = calcular_fft(senal_modulada)
plt.subplot(3, 2, 5)
plt.plot(xf, yf)
plt.title("FFT Señal AM")

# FFT señal con ruido
xf, yf = calcular_fft(senal_ruido)
plt.subplot(3, 2, 6)
plt.plot(xf, yf)
plt.title("FFT con Ruido")

plt.tight_layout()
plt.show()