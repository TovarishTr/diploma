import matplotlib
matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import sqlite3
from datetime import datetime
import control as ctrl

# =========================
# 1. ПАРАМЕТРЫ СИСТЕМЫ
# =========================

T1 = 0.01
T2 = 0.5

Kp = 0.6996
Kd = 0.3944
K = 1.05

num_obj = [1.2, 0.8]
den_obj = [1.0, 0.4, 2.2, 0.3]

num_add = [1.0]
den_add = [1.0, 0.3, 8]

num_corr = [T1, 1.0]
den_corr = [T2, 1.0]

# =========================
# 2. ФОРМИРОВАНИЕ ЗВЕНЬЕВ
# =========================

W_obj = ctrl.TransferFunction(num_obj, den_obj)
W_add = ctrl.TransferFunction(num_add, den_add)
W_corr = ctrl.TransferFunction(num_corr, den_corr)
W_pd = ctrl.TransferFunction([Kd, Kp], [1])

W_open = K * W_pd * W_obj * W_add * W_corr
W_closed = ctrl.feedback(W_open, 1)

# =========================
# 3. ВРЕМЕННЫЕ ХАРАКТЕРИСТИКИ
# =========================

t = np.linspace(0, 30, 5000)
t_out, y_out = ctrl.step_response(W_closed, T=t)

y_final = y_out[-1]
static_error = abs(1 - y_final)

y_max = np.max(y_out)
overshoot = 0.0
if y_final != 0:
    overshoot = max(0, (y_max - y_final) / abs(y_final) * 100)

settling_time = None
band = 0.05 * abs(y_final) if y_final != 0 else 0.05

for i in range(len(y_out)):
    tail = y_out[i:]
    if np.all(np.abs(tail - y_final) <= band):
        settling_time = t_out[i]
        break

if settling_time is None:
    settling_time = t_out[-1]

# Дополнительно: время переходного процесса через встроенную функцию
try:
    step_info = ctrl.step_info(W_closed, T=t_out, SettlingTimeThreshold=0.05)
    settling_time_auto = step_info.get('SettlingTime', settling_time)
except Exception:
    settling_time_auto = settling_time

# =========================
# 4. ЧАСТОТНЫЕ ХАРАКТЕРИСТИКИ
# =========================

w = np.logspace(-2, 3, 2000)

mag, phase, omega = ctrl.bode(W_open, w, plot=False)
mag = np.squeeze(mag)
phase = np.squeeze(phase)
omega = np.squeeze(omega)

mag_db = 20 * np.log10(mag)
phase_deg = np.degrees(phase)

mag_cl, phase_cl, omega_cl = ctrl.bode(W_closed, w, plot=False)
mag_cl = np.squeeze(mag_cl)
omega_cl = np.squeeze(omega_cl)

res_index = np.argmax(mag_cl)
resonant_frequency = omega_cl[res_index]
resonant_peak = mag_cl[res_index]

gm, pm, wg, wp = ctrl.margin(W_open)

if gm is None or np.isinf(gm) or gm <= 0:
    gm_db = np.inf
else:
    gm_db = 20 * np.log10(gm)

# =========================
# 5. ПОСТРОЕНИЕ И СОХРАНЕНИЕ ГРАФИКОВ
# =========================

# АЧХ / ФЧХ
plt.figure(figsize=(10, 8))
plt.subplot(2, 1, 1)
plt.semilogx(omega, mag, linewidth=1.5)
plt.title("АЧХ")
plt.ylabel("Амплитуда")
plt.grid(True, which="both")

plt.subplot(2, 1, 2)
plt.semilogx(omega, phase_deg, linewidth=1.5)
plt.title("ФЧХ")
plt.xlabel("Частота, рад/с")
plt.ylabel("Фаза, град")
plt.grid(True, which="both")
plt.tight_layout()
plt.savefig("achh_fchh.png", dpi=300, bbox_inches="tight")
plt.close()

# ЛАЧХ
plt.figure(figsize=(10, 5))
plt.semilogx(omega, mag_db, linewidth=1.5)
plt.axhline(0, color='r', linestyle='--', linewidth=1)
plt.title("ЛАЧХ")
plt.xlabel("Частота, рад/с")
plt.ylabel("Амплитуда, дБ")
plt.grid(True, which="both")
plt.tight_layout()
plt.savefig("lachh.png", dpi=300, bbox_inches="tight")
plt.close()

# Годограф Найквиста
plt.figure(figsize=(7, 7))
ctrl.nyquist_plot(W_open, omega)
plt.plot(-1, 0, 'ro', label='Критическая точка (-1, j0)')
plt.title("Годограф Найквиста")
plt.legend()
plt.grid(True)
plt.axis("equal")
plt.tight_layout()
plt.savefig("nyquist.png", dpi=300, bbox_inches="tight")
plt.close()

# Переходная характеристика
plt.figure(figsize=(10, 5))
plt.plot(t_out, y_out, linewidth=1.5, label='y(t)')
plt.axhline(y_final, color='g', linestyle='--', linewidth=1, label='Установившееся значение')
plt.axvline(settling_time, color='r', linestyle='--', linewidth=1, label='Время переходного процесса')
plt.title("Переходная характеристика")
plt.xlabel("Время, с")
plt.ylabel("y(t)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("step_response.png", dpi=300, bbox_inches="tight")
plt.close()

# =========================
# 6. ВЫВОД ПОКАЗАТЕЛЕЙ
# =========================

print("Основные показатели качества системы:")
print(f"Время переходного процесса (ручной расчёт): {settling_time:.4f} с")
print(f"Время переходного процесса (step_info): {settling_time_auto:.4f} с")
print(f"Время регулирования: {settling_time:.4f} с")
print(f"Перерегулирование: {overshoot:.2f} %")
print(f"Статическая ошибка: {static_error:.6f}")
print(f"Резонансная частота: {resonant_frequency:.4f} рад/с")
print(f"Резонансный пик: {resonant_peak:.4f}")
print(f"Запас устойчивости по фазе: {pm:.2f} град")
print(f"Запас устойчивости по амплитуде: {gm_db:.2f} дБ")
print(f"Частота среза по фазе: {wp:.4f} рад/с" if wp is not None else "Частота среза по фазе: не определена")
print(f"Частота среза по амплитуде: {wg:.4f} рад/с" if wg is not None else "Частота среза по амплитуде: не определена")

print("Сохранены файлы:")
print("- achh_fchh.png")
print("- lachh.png")
print("- nyquist.png")
print("- step_response.png")

# =========================
# 7. СОХРАНЕНИЕ В SQLITE
# =========================

conn = sqlite3.connect("simulation_results.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS simulation_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    T1 REAL,
    T2 REAL,
    Kp REAL,
    Kd REAL,
    K REAL,
    settling_time REAL,
    settling_time_auto REAL,
    overshoot REAL,
    static_error REAL,
    resonant_frequency REAL,
    resonant_peak REAL,
    phase_margin REAL,
    gain_margin_db REAL
)
""")

cursor.execute("""
INSERT INTO simulation_results (
    timestamp, T1, T2, Kp, Kd, K,
    settling_time, settling_time_auto, overshoot, static_error,
    resonant_frequency, resonant_peak,
    phase_margin, gain_margin_db
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
""", (
    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    T1, T2, Kp, Kd, K,
    float(settling_time),
    float(settling_time_auto),
    float(overshoot),
    float(static_error),
    float(resonant_frequency),
    float(resonant_peak),
    float(pm) if pm is not None else None,
    float(gm_db) if np.isfinite(gm_db) else None
))

conn.commit()
conn.close()

print("Результаты сохранены в базу данных SQLite: simulation_results.db")