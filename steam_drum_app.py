import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from iapws import IAPWS97
import control as ctrl

# --- Constants ---
K = 0.5
tau = 60.0
theta = 10.0
FW_MIN = 0.0
FW_MAX = 5.0
NOISE_STD = 0.02
time = np.linspace(0, 300, 1000)

# --- Sidebar Inputs ---
st.sidebar.title("Steam Drum Inputs")
mode = st.sidebar.selectbox("Control Mode", ["Automatic", "Manual"])
manual_fw = st.sidebar.slider("Manual Feedwater (kg/s)", 0.0, 5.0, 1.0)
Kc = st.sidebar.slider("Kc", 0.1, 5.0, 1.0)
Ti = st.sidebar.slider("Ti", 10.0, 150.0, 70.0)
Td = st.sidebar.slider("Td", 0.0, 30.0, 5.0)
P = st.sidebar.slider("Pressure (MPa)", 1.0, 20.0, 10.0)
T = st.sidebar.slider("Temperature (°C)", 200.0, 600.0, 500.0)
Fw_val = st.sidebar.slider("Nominal Feedwater (kg/s)", 0.0, 5.0, 1.0)
Fs_val = st.sidebar.slider("Steam Flow (kg/s)", 0.0, 5.0, 1.0)
SP_val = st.sidebar.slider("Level Setpoint (m)", 0.5, 2.0, 1.0)
sensor_fault = st.sidebar.checkbox("Sensor Fault")
actuator_fault = st.sidebar.checkbox("Actuator Fault")

# --- Densities ---
def get_densities(P_mpa, T_c):
    try:
        T_k = T_c + 273.15
        state = IAPWS97(P=P_mpa, T=T_k)
        rho_s = 1 / state.v
        water = IAPWS97(P=P_mpa, x=0)
        rho_w = 1 / water.v
        return rho_w, rho_s
    except:
        return 1000.0, 0.6

rho_w, rho_s = get_densities(P, T)
K_eff = (1 / rho_w + 1 / rho_s) / 2 * K

# --- Transfer Functions ---
G_nodelay = ctrl.tf([K_eff], [tau, 1])
num_delay, den_delay = ctrl.pade(theta, 1)
delay = ctrl.tf(num_delay, den_delay)
G = ctrl.series(G_nodelay, delay)
C = ctrl.tf([Kc * Td, Kc, Kc / Ti], [1, 0])
sys_closed = ctrl.feedback(ctrl.series(C, G), 1)

# --- Simulation ---
ref_input = np.ones_like(time) * SP_val
disturbance = np.ones_like(time) * Fs_val

if mode == "Manual":
    controller_output = np.ones_like(time) * manual_fw
elif actuator_fault:
    controller_output = np.ones_like(time) * 2.5
else:
    controller_output = ctrl.forced_response(ctrl.series(C, G), T=time, U=ref_input)[1]

controller_output_clamped = np.clip(controller_output, FW_MIN, FW_MAX)
_, y_disturbance, _ = ctrl.forced_response(ctrl.series(ctrl.tf([-K_eff], [tau, 1]), delay), T=time, U=disturbance)
y_total = controller_output_clamped + y_disturbance

if sensor_fault:
    y_total_noisy = np.ones_like(time) * y_total[0] + np.random.normal(0, NOISE_STD * 5, size=len(y_total))
else:
    y_total_noisy = y_total + np.random.normal(0, NOISE_STD, size=len(y_total))

# --- Alarms ---
st.markdown("### 🚨 Alarms & Operator Messages")
if sensor_fault:
    st.error("Sensor fault detected: Level readings unreliable.")
if actuator_fault:
    st.warning("Actuator fault: Feedwater valve may be stuck.")
if np.any(controller_output_clamped >= FW_MAX):
    st.warning("Feedwater flow at maximum limit.")
if np.any(controller_output_clamped <= FW_MIN):
    st.warning("Feedwater flow at minimum limit.")

# --- Plots ---
fig, ax = plt.subplots(2, 1, figsize=(10, 6))
ax[0].plot(time, y_total, label='True Level')
ax[0].plot(time, y_total_noisy, '--', label='Measured Level')
ax[0].axhline(SP_val, color='gray', linestyle='--', label='Setpoint')
ax[0].set_title("Drum Level")
ax[0].legend()
ax[0].grid(True)

ax[1].plot(time, controller_output_clamped, label='Feedwater Flow', color='green')
ax[1].axhline(FW_MAX, color='red', linestyle='--', label='Max Flow')
ax[1].axhline(FW_MIN, color='blue', linestyle='--', label='Min Flow')
ax[1].set_title("Controller Output")
ax[1].legend()
ax[1].grid(True)

st.pyplot(fig)

# --- Export CSV ---
df = pd.DataFrame({
    'Time (s)': time,
    'Drum Level (True)': y_total,
    'Drum Level (Noisy)': y_total_noisy,
    'Feedwater Flow (kg/s)': controller_output_clamped
})
csv = df.to_csv(index=False).encode('utf-8')
st.download_button("📄 Download Simulation Data", data=csv, file_name="steam_drum_simulation.csv", mime='text/csv')