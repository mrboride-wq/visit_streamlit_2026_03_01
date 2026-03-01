import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


plt.rcParams['font.family'] = 'Meiryo'

st.subheader('確率分布の実験')

"""
### 正規分布
母数（パラメータ）を変化させたときのグラフの変化の確認
"""

# 期待値と分散を指定
mu_val = st.sidebar.slider('正規分布の期待値', min_value=-5.0, max_value=5.0, step=0.01, value=0.0)
sigma_val = st.sidebar.slider('正規分布の分散', min_value=0.1, max_value=20.0, step=0.1, value=1.0)

# 正確な綴りは linspace (eは不要)
x_1 = np.linspace(-10, 10, 100)
# scipyの引数名は loc と scale
z = stats.norm.pdf(x_1, loc=mu_val, scale=sigma_val)

fig_norm, ax1 = plt.subplots()
ax1.plot(x_1, z, label='std_norm')
ax1.legend()
st.pyplot(fig_norm)

"""
### ポアソン分布
母数（パラメータ）を変化させたときのグラフの変化の確認
"""

# 期待値を指定
lam = st.sidebar.slider('ポアソン分布の期待値', min_value=0, max_value=30, step=1, value=5)

x_2 = np.linspace(0, 30, 31)
# poisson.pmf のパラメータ名は mu
r = stats.poisson.pmf(x_2, mu=lam)

fig_pois, ax2 = plt.subplots()
ax2.bar(x_2, height=r, color='#00A968', label='poisson')
ax2.legend()
st.pyplot(fig_pois)

st.subheader('数理モデルの実験')

# SIRモデルの関数
def SIR(t, y, beta, gamma):
    dSdt = -beta * y[0] * y[1]
    dIdt = beta * y[0] * y[1] - gamma * y[1]
    dRdt = gamma * y[1]
    return [dSdt, dIdt, dRdt]

# 初期值の設定
T = 200
S0 = 999
I0 = 1
R0 = 0

r0 = st.sidebar.slider('基本再生産数', min_value=1.0, max_value=10.0, step=0.01, value=2.5)
days = st.sidebar.slider('回復率（回復までの日数）', min_value=1, max_value=20, step=1, value=10)
gamma_val = 1 / days
beta_val = r0 * gamma_val / S0

# 分析
solve = solve_ivp(
    fun=SIR,
    t_span=[0, T],
    y0=[S0, I0, R0],
    args=(beta_val, gamma_val),
    dense_output=True,
)

# 分析結果の可視化
fig_sir, ax3 = plt.subplots(figsize=(6, 4))
ax3.plot(solve.t, solve.y.T)
ax3.set_xlabel('day')
ax3.set_ylabel('population')
ax3.legend(['Susceptible', 'Infectious', 'Removed'])
st.pyplot(fig_sir)
