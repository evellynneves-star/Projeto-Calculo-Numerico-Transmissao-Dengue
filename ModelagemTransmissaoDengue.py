# =============================================================================
# ANÁLISE DE DENGUE COM MODELO SIR
# -----------------------------------------------------------------------------
# Roteiro do script:
#   1. Carregar e preparar os dados semanais de dengue + clima
#   2. Dividir a série em "temporadas" (de SE40 de um ano até SE40 do seguinte)
#   3. Análise exploratória: picos, sazonalidade, correlação com clima
#   4. Métodos numéricos para o modelo SIR: Euler x Runge-Kutta 4 (RK4)
#   5. Calibração do SIR (beta e rho) em cada temporada com curve_fit
#   6. Integração numérica (retângulo x trapézio) e bisseção para achar o pico
#   7. Comparação modelo x dados, sensibilidade a gamma e relação R0 x clima
#   8. Simulação de cenários de intervenção (redução de beta)
#
# Notação do modelo SIR:
#   S = suscetíveis | I = infectados | R = recuperados | N = população efetiva
#   beta  = taxa de transmissão     | gamma = taxa de recuperação (1/período infeccioso)
#   R0 = beta / gamma (nº médio de casos secundários por caso)
#   rho = fração da população que participa da epidemia (N_efetivo = rho * pop)
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit      # ajuste de curvas por mínimos quadrados
from scipy.stats import spearmanr         # correlação de postos (robusta a outliers)

# Estilo padrão de todos os gráficos
plt.rcParams.update({"figure.figsize": (10, 4.5), "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 11})

# -----------------------------------------------------------------------------
# PARÂMETROS GLOBAIS
# -----------------------------------------------------------------------------
CAMINHO_CSV = "dengue_1-53.csv"   # arquivo local (cache dos dados)
SE_INICIO_TEMPORADA = 40          # a temporada começa na semana epidemiológica 40 (~outubro)
H_PASSO = 0.25                    # passo do RK4 usado na calibração (em semanas)
H_FINO = 0.05                     # passo fino, para integrações/bisseção mais precisas
TOL_BISSECAO = 1e-4               # critério de parada da bisseção (largura do intervalo)
MAX_IT_BISSECAO = 100             # limite de iterações da bisseção (segurança)
GAMMA_FIXO = 0.25                 # gamma fixo na calibração (período infeccioso = 4 semanas)
REDUCAO_BETA = 0.20               # intervenção: reduz beta em 20%
TEMPORADA_DEMO = "2023/24"        # temporada usada nas demonstrações e cenários

# API InfoDengue (geocode 3549904 = São José dos Campos), semanas 1-53, anos 2015-2025
URL_API = ("https://info.dengue.mat.br/api/alertcity?geocode=3549904&disease=dengue"
           "&format=csv&ew_start=1&ew_end=53&ey_start=2015&ey_end=2025")

# =============================================================================
# 1. CARGA E PREPARAÇÃO DOS DADOS
# =============================================================================
# Tenta usar o CSV local; se não existir, baixa direto da API.
try:
    df = pd.read_csv(CAMINHO_CSV)
    print("Lido do arquivo:", CAMINHO_CSV)
except FileNotFoundError:
    df = pd.read_csv(URL_API)
    print("Arquivo não encontrado: dados baixados da API.")

# Converte a data de início da semana e ordena cronologicamente
df["data_iniSE"] = pd.to_datetime(df["data_iniSE"])
df = df.sort_values("data_iniSE").reset_index(drop=True)

# A coluna SE vem no formato AAAASS (ex.: 202340). Separa em ano e semana.
df["ano"] = df["SE"] // 100
df["se"] = df["SE"] % 100

# Mantém só as colunas que serão usadas
df = df[["data_iniSE", "SE", "ano", "se", "casos_est", "casos", "Rt", "pop",
         "tempmed", "tempmin", "tempmax", "umidmed", "umidmin", "umidmax"]]

# Semanas sem medição de clima são preenchidas por interpolação linear
clima = ["tempmed", "tempmin", "tempmax", "umidmed", "umidmin", "umidmax"]
print("Semanas sem clima, interpoladas:", int(df["tempmed"].isna().sum()))
df[clima] = df[clima].interpolate(limit_direction="both")

print(f"{len(df)} semanas, de {df.data_iniSE.min().date()} a {df.data_iniSE.max().date()}")
print(df.tail(3).to_string())


# =============================================================================
# 2. DIVISÃO EM TEMPORADAS
# =============================================================================
def montar_temporadas(df):
    """Divide a série em temporadas epidemiológicas.

    Cada temporada vai da SE40 de um ano até a semana anterior à SE40 do ano
    seguinte (assim o pico, que ocorre no verão, fica no meio da temporada e
    não cortado entre dois anos). Retorna um dicionário {"2015/16": DataFrame, ...}
    em que a coluna 'sem' conta as semanas desde o início (0 = SE40).
    """
    temporadas = {}
    for ano in range(df.ano.min(), df.ano.max()):
        # Datas de início desta temporada e da próxima
        ini = df[(df.ano == ano) & (df.se == SE_INICIO_TEMPORADA)].data_iniSE
        fim = df[(df.ano == ano + 1) & (df.se == SE_INICIO_TEMPORADA)].data_iniSE
        if ini.empty or fim.empty:      # temporada incompleta nos dados: ignora
            continue
        t = df[(df.data_iniSE >= ini.iloc[0]) & (df.data_iniSE < fim.iloc[0])].reset_index(drop=True)
        t["sem"] = np.arange(len(t))    # semana relativa da temporada
        temporadas[f"{ano}/{str(ano + 1)[2:]}"] = t
    return temporadas

temporadas = montar_temporadas(df)
print({nome: len(t) for nome, t in temporadas.items()})   # nº de semanas por temporada


# =============================================================================
# 3. ANÁLISE EXPLORATÓRIA
# =============================================================================

# --- 3.1 Tabela-resumo do pico de cada temporada -----------------------------
linhas = []
for nome, t in temporadas.items():
    i = t["casos_est"].idxmax()     # posição da semana com mais casos
    linhas.append({"temporada": nome, "SE_pico": int(t.se[i]), "data_pico": t.data_iniSE[i].date(),
                   "sem_pico": int(t["sem"][i]), "casos_no_pico": int(t.casos_est[i]),
                   "total_casos": int(t.casos_est.sum()),
                   "temp_no_pico": round(t.tempmed[i], 1), "umid_no_pico": round(t.umidmed[i], 1)})
tab_picos = pd.DataFrame(linhas)
print(tab_picos.to_string(index=False))
print(f"\nMediana da semana do pico: SE {int(tab_picos.SE_pico.median())}  |  "
      f"intervalo: SE {tab_picos.SE_pico.min()} a SE {tab_picos.SE_pico.max()}")

# --- 3.2 Curvas epidêmicas sobrepostas ---------------------------------------
# Esquerda: casos absolutos (escala log). Direita: normalizados pelo próprio
# pico, o que permite comparar APENAS o momento (timing) das epidemias.
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
ticks, rotulos = [0, 13, 26, 39, 52], ["SE40\n(out)", "SE1\n(jan)", "SE14\n(abr)", "SE27\n(jul)", "SE40\n(out)"]
for nome, t in temporadas.items():
    destaque = (nome == TEMPORADA_DEMO)          # destaca a temporada de demonstração
    kw = dict(lw=2.8 if destaque else 1, alpha=1 if destaque else 0.6, label=nome)
    axs[0].plot(t["sem"], t.casos_est, **kw)
    axs[1].plot(t["sem"], t.casos_est / t.casos_est.max(), **kw)
axs[0].set_yscale("log")
axs[0].set_title("Casos por semana (escala log)")
axs[1].set_title("Cada temporada dividida pelo seu pico (compara o TIMING)")
for ax in axs:
    ax.set_xticks(ticks); ax.set_xticklabels(rotulos); ax.set_xlabel("Semana da temporada")
axs[0].set_ylabel("Casos estimados"); axs[1].set_ylabel("Fração do pico")
axs[1].legend(ncol=2, fontsize=8)
plt.tight_layout(); plt.show()

# --- 3.3 Sazonalidade mensal: casos x temperatura -----------------------------
# Agrupa todos os anos por mês do calendário (1 a 12).
mes = df.groupby(df.data_iniSE.dt.month).agg(casos=("casos_est", "median"),
                                              temp=("tempmed", "mean"), umid=("umidmed", "mean"))
nomes_mes = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]

fig, ax = plt.subplots()
ax.bar(nomes_mes, mes.casos, color="crimson", alpha=0.7)
ax.set_ylabel("Mediana de casos por semana", color="crimson")
ax2 = ax.twinx(); ax2.grid(False)               # segundo eixo y para a temperatura
ax2.plot(nomes_mes, mes.temp, "o-", color="orange"); ax2.set_ylabel("Temperatura média (°C)", color="orange")
ax.set_title("Sazonalidade: casos (barras) e temperatura (linha), 2015-2025")
plt.tight_layout(); plt.show()
# idxmax() devolve o número do mês (1-12); o "-1" converte para índice da lista
print("Mês mais quente:", nomes_mes[mes.temp.idxmax() - 1], "| mês com maior mediana de casos:", nomes_mes[mes.casos.idxmax() - 1])

# --- 3.4 Correlação defasada (lag) entre clima e casos -----------------------
# Ideia: o clima de "l" semanas atrás influencia os casos de hoje (ciclo do
# mosquito + incubação). Testa defasagens de 0 a 16 semanas.
df["log_casos"] = np.log1p(df["casos_est"])     # log(1+x) reduz a assimetria dos casos
variaveis = ["tempmed", "umidmed"]
defasagens = range(0, 17)

# shift(l) desloca a série do clima l semanas para frente, alinhando
# "clima de l semanas atrás" com "casos de hoje". Spearman ignora os NaN criados.
corr = {v: [spearmanr(df[v].shift(l), df["log_casos"], nan_policy="omit")[0] for l in defasagens]
        for v in variaveis}

fig, ax = plt.subplots()
for v, c in corr.items():
    ax.plot(list(defasagens), c, "o-", label=v)
    print(f"{v}: maior correlação = {max(c):.2f} com defasagem de {int(np.argmax(c))} semanas")
ax.set_xlabel("Defasagem do clima (semanas antes)"); ax.set_ylabel("Correlação de Spearman")
ax.set_title("Quanto o clima de l semanas atrás se relaciona com os casos de hoje"); ax.legend()
plt.tight_layout(); plt.show()

# --- 3.5 Clima na janela que antecede o pico ---------------------------------
# Usa a melhor defasagem da temperatura (±1 semana) como janela de interesse.
melhor = int(np.argmax(corr["tempmed"]))
JANELA = (max(0, melhor - 1), melhor + 1)       # (mínimo, máximo) de semanas antes do pico
print(f"Janela: de {JANELA[0]} a {JANELA[1]} semanas antes do pico\n")
linhas = []
for nome, t in temporadas.items():
    i = int(t["casos_est"].idxmax())            # posição do pico
    # Recorte das semanas [pico - JANELA[1], pico - JANELA[0]] (loc inclui os dois extremos)
    j = t.loc[max(0, i - JANELA[1]): max(0, i - JANELA[0])]
    linhas.append({"temporada": nome,
                   "temp_pre_pico": round(j.tempmed.mean(), 1), "umid_pre_pico": round(j.umidmed.mean(), 1),
                   "temp_temporada": round(t.tempmed.mean(), 1), "umid_temporada": round(t.umidmed.mean(), 1)})
tab_clima = pd.DataFrame(linhas)
print(tab_clima.to_string(index=False))
print("\nMédia (10 temporadas):\n", tab_clima.drop(columns="temporada").mean().round(1).to_string())


# =============================================================================
# 4. MODELO SIR E MÉTODOS NUMÉRICOS
# =============================================================================
def sir_rhs(y, t, beta_fun, gamma, N):
    """Lado direito das EDOs do SIR: devolve [dS/dt, dI/dt, dR/dt].

        dS/dt = -beta(t) * S * I / N
        dI/dt =  beta(t) * S * I / N - gamma * I
        dR/dt =  gamma * I

    'beta_fun' é uma função do tempo, o que permite beta variável (intervenções).
    """
    S, I, R = y
    b = beta_fun(t)
    return np.array([-b * S * I / N,
                      b * S * I / N - gamma * I,
                      gamma * I])

def euler(y0, beta_fun, gamma, N, T, h):
    """Método de Euler explícito (ordem 1): y_{k+1} = y_k + h * f(y_k).

    Integra de t=0 até t=T com passo h. Retorna (tempos, matriz Y de shape (n+1, 3)).
    """
    n = int(round(T / h))               # número de passos
    t = np.arange(n + 1) * h
    Y = np.zeros((n + 1, 3)); Y[0] = y0
    for k in range(n):
        Y[k + 1] = Y[k] + h * sir_rhs(Y[k], t[k], beta_fun, gamma, N)
    return t, Y

def rk4(y0, beta_fun, gamma, N, T, h):
    """Runge-Kutta clássico de 4ª ordem: média ponderada de 4 inclinações (k1..k4).

    Mesma interface do Euler, porém com erro muito menor para o mesmo passo h.
    """
    n = int(round(T / h))
    t = np.arange(n + 1) * h
    Y = np.zeros((n + 1, 3)); Y[0] = y0
    for k in range(n):
        y, tk = Y[k], t[k]
        k1 = sir_rhs(y,              tk,         beta_fun, gamma, N)   # inclinação no início
        k2 = sir_rhs(y + h / 2 * k1, tk + h / 2, beta_fun, gamma, N)   # no meio, usando k1
        k3 = sir_rhs(y + h / 2 * k2, tk + h / 2, beta_fun, gamma, N)   # no meio, usando k2
        k4 = sir_rhs(y + h * k3,     tk + h,     beta_fun, gamma, N)   # no fim, usando k3
        Y[k + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, Y


# =============================================================================
# 4.1 TESTE DE CONVERGÊNCIA: Euler x RK4
# Epidemia sintética (parâmetros fictícios) para medir a ordem de cada método.
# =============================================================================
beta_t, gamma_t, N_t, I0_t, T_t = 1.2, 0.7, 1e5, 10.0, 20   # parâmetros de teste
y0_t = [N_t - I0_t, I0_t, 0.0]                                # condição inicial [S, I, R]
bf = lambda t: beta_t                                         # beta constante

# Solução de referência: RK4 com passo minúsculo (h = 1/512), considerada "exata".
H_REF = 1 / 512
_, Yref = rk4(y0_t, bf, gamma_t, N_t, T_t, H_REF)
I_ref = Yref[::512, 1]          # amostra a referência nas semanas inteiras (0, 1, 2, ...)

# Para cada passo h, calcula o erro máximo em I(t) em relação à referência
hs = [1, 0.5, 0.25, 0.125]
err_eu, err_rk = [], []
for h in hs:
    k = int(round(1 / h))       # a cada k passos cai numa semana inteira
    _, Ye = euler(y0_t, bf, gamma_t, N_t, T_t, h)
    _, Yr = rk4(y0_t, bf, gamma_t, N_t, T_t, h)
    err_eu.append(np.max(np.abs(Ye[::k, 1] - I_ref)))
    err_rk.append(np.max(np.abs(Yr[::k, 1] - I_ref)))

# A ordem do método é a inclinação da reta log(erro) x log(h)
ordem_eu = np.polyfit(np.log(hs), np.log(err_eu), 1)[0]
ordem_rk = np.polyfit(np.log(hs), np.log(err_rk), 1)[0]
print(f"{'h':>7} {'erro Euler':>14} {'erro RK4':>14}")
for h, a, b in zip(hs, err_eu, err_rk):
    print(f"{h:>7} {a:>14.4g} {b:>14.4g}")
print(f"\nOrdem estimada: Euler ≈ {ordem_eu:.2f} (teórica 1)  |  RK4 ≈ {ordem_rk:.2f} (teórica 4)")

# Gráficos: erro x passo (esquerda) e curvas com h = 1 semana (direita)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
axs[0].loglog(hs, err_eu, "o-", label="Euler"); axs[0].loglog(hs, err_rk, "s-", label="RK4")
axs[0].set_xlabel("passo h (semanas)"); axs[0].set_ylabel("erro máximo em I(t)")
axs[0].set_title("Erro × passo (log-log)"); axs[0].legend()
_, Ye1 = euler(y0_t, bf, gamma_t, N_t, T_t, 1); _, Yr1 = rk4(y0_t, bf, gamma_t, N_t, T_t, 1)
axs[1].plot(range(T_t + 1), I_ref, "k-", lw=2.5, label="Referência (RK4, h=1/512)")
axs[1].plot(range(T_t + 1), Ye1[:, 1], "o--", label="Euler h=1")
axs[1].plot(range(T_t + 1), Yr1[:, 1], "s--", label="RK4 h=1")
axs[1].set_xlabel("semana"); axs[1].set_ylabel("Infectados I(t)"); axs[1].set_title("Mesmo passo (h = 1 semana)"); axs[1].legend()
plt.tight_layout(); plt.show()


# =============================================================================
# 5. CALIBRAÇÃO DO MODELO NOS DADOS REAIS
# =============================================================================
def novos_casos_modelo(beta, gamma, rho, pop, I0, n_sem, h=H_PASSO):
    """Simula o SIR e devolve os NOVOS CASOS por semana (comparáveis aos dados).

    Novos casos na semana = queda de S entre o início e o fim da semana,
    isto é, -diff(S) amostrado nas semanas inteiras.
    A população efetiva é N_ef = rho * pop (nem todos participam da epidemia).
    """
    N_ef = rho * pop
    y0 = [N_ef - I0, I0, 0.0]
    _, Y = rk4(y0, lambda t: beta, gamma, N_ef, n_sem, h)
    S_sem = Y[::int(round(1 / h)), 0]       # S nas semanas inteiras
    return -np.diff(S_sem)                   # S só diminui => -diff = novos casos

def calibrar(t, gamma=GAMMA_FIXO):
    """Ajusta beta e rho de uma temporada aos casos observados (mínimos quadrados).

    gamma é mantido fixo (não identificável só com dados de incidência).
    Tenta dois chutes iniciais e fica com o de menor soma dos erros quadrados (SSE).
    Retorna um dicionário com parâmetros, R0, R², série simulada e dados auxiliares.
    """
    obs = t["casos_est"].to_numpy(float)                          # casos observados
    n, pop, I0 = len(obs), float(t["pop"].iloc[0]), max(obs[0], 1.0)   # I0 >= 1 para evitar zero
    # Função a ajustar: o 1º argumento (sem) é exigido pelo curve_fit mas não é usado,
    # pois novos_casos_modelo já devolve um valor por semana.
    f = lambda sem, beta, rho: novos_casos_modelo(beta, gamma, rho, pop, I0, n)
    melhor = None
    for chute in [(1.5 * gamma, 0.1), (1.2 * gamma, 0.02)]:      # chutes iniciais (beta, rho)
        try:
            popt, _ = curve_fit(f, np.arange(n), obs, p0=chute,
                                bounds=([0.02, 0.001], [10, 1]), maxfev=5000)
        except RuntimeError:                                      # não convergiu: tenta o próximo chute
            continue
        sse = np.sum((obs - f(None, *popt)) ** 2)
        if melhor is None or sse < melhor[0]:
            melhor = (sse, popt)
    sse, (beta, rho) = melhor
    sim = f(None, beta, rho)
    r2 = 1 - sse / np.sum((obs - obs.mean()) ** 2)               # coeficiente de determinação
    return dict(beta=beta, gamma=gamma, rho=rho, R0=beta / gamma, r2=r2,
                sim=sim, obs=obs, pop=pop, I0=I0, n=n)


# =============================================================================
# 6. INTEGRAÇÃO NUMÉRICA E BISSEÇÃO
# =============================================================================
def trapezio(y, x):
    """Regra do trapézio composta (ordem 2): integral de y(x) em pontos x não necessariamente uniformes."""
    return np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2)

def retangulo(y, x):
    """Regra do retângulo à esquerda (ordem 1): usa o valor no início de cada subintervalo."""
    return np.sum((x[1:] - x[:-1]) * y[:-1])

# --- 6.1 Comparação retângulo x trapézio --------------------------------------
# O total de infectados no período é a integral da taxa de infecção beta*S*I/N,
# e também é igual a S(0) - S(T). Isso fornece o valor "exato" para comparar.
T_int = 20
t_f, Y_f = rk4(y0_t, bf, gamma_t, N_t, T_int, H_FINO)      # solução com passo fino
taxa = beta_t * Y_f[:, 0] * Y_f[:, 1] / N_t                 # taxa instantânea de novas infecções
exato = Y_f[0, 0] - Y_f[-1, 0]
print(f"Total exato S(0)-S(T) = {exato:,.1f}\n")
print(f"{'h':>6} {'retângulo':>14} {'erro':>10} {'trapézio':>14} {'erro':>10}")
for h in [1, 0.5, 0.25]:
    k = int(round(h / H_FINO))                              # subamostra a malha fina para o passo h
    tr, ya = t_f[::k], taxa[::k]
    a, b = retangulo(ya, tr), trapezio(ya, tr)
    print(f"{h:>6} {a:>14,.1f} {abs(a-exato):>10.2f} {b:>14,.1f} {abs(b-exato):>10.2f}")

def semana_do_pico(beta, gamma, N_ef, y0, T):
    """Acha, por bisseção, o instante do pico de NOVOS CASOS (não de I).

    Novos casos = beta*S*I/N. Derivando e igualando a zero, o pico ocorre quando
        f(t) = beta * (S - I) / N - gamma = 0.
    Esse pico acontece ANTES do máximo de I, então a busca é feita no
    intervalo [0, instante do máximo de I].

    Retorna (instante do pico, nº de iterações). Casos especiais:
      - f(0) <= 0  : a epidemia já começa em queda -> pico em t = 0
      - f(b)  > 0  : não há mudança de sinal no intervalo -> pico = NaN
    """
    t, Y = rk4(y0, lambda tt: beta, gamma, N_ef, T, H_FINO)
    S, I = Y[:, 0], Y[:, 1]
    # f(t) avaliada por interpolação linear da solução numérica
    f = lambda tt: beta * (np.interp(tt, t, S) - np.interp(tt, t, I)) / N_ef - gamma
    a, b = 0.0, t[np.argmax(I)]             # intervalo de busca [a, b]
    if f(a) <= 0:  return 0.0, 0
    if f(b) > 0:   return np.nan, 0
    it = 0
    while (b - a) > TOL_BISSECAO and it < MAX_IT_BISSECAO:
        m = (a + b) / 2                      # ponto médio
        if f(a) * f(m) <= 0: b = m           # raiz está em [a, m]
        else:                a = m           # raiz está em [m, b]
        it += 1
    return (a + b) / 2, it

# --- 6.2 Validação da bisseção no caso sintético -------------------------------
# Compara com o máximo direto da curva de novos casos na malha (precisão = H_FINO).
sem_b, it_b = semana_do_pico(beta_t, gamma_t, N_t, y0_t, 30)
_, Yt = rk4(y0_t, bf, gamma_t, N_t, 30, H_FINO)
sem_max = np.argmax(beta_t * Yt[:, 0] * Yt[:, 1] / N_t) * H_FINO
print(f"Bisseção: pico em t = {sem_b:.3f} semanas ({it_b} iterações)  |  máximo direto na malha: {sem_max:.2f} semanas")


# =============================================================================
# 7. APLICAÇÃO ÀS TEMPORADAS REAIS
# =============================================================================
# Calibra cada temporada e calcula o pico previsto pela bisseção.
resultados = {}
for nome, t in temporadas.items():
    r = calibrar(t)
    N_ef = r["rho"] * r["pop"]
    y0 = [N_ef - r["I0"], r["I0"], 0.0]
    r["sem_pico_mod"], r["it_bissecao"] = semana_do_pico(r["beta"], r["gamma"], N_ef, y0, r["n"])
    r["sem_pico_obs"] = int(np.argmax(r["obs"]))        # pico observado (semana da temporada)
    resultados[nome] = r

# Tabela consolidada: parâmetros ajustados, qualidade do ajuste e picos
tab = pd.DataFrame({
    "beta": {k: v["beta"] for k, v in resultados.items()},
    "gamma": {k: v["gamma"] for k, v in resultados.items()},
    "rho": {k: v["rho"] for k, v in resultados.items()},
    "R0": {k: v["R0"] for k, v in resultados.items()},
    "R2": {k: v["r2"] for k, v in resultados.items()},
    "pico_obs (sem)": {k: v["sem_pico_obs"] for k, v in resultados.items()},
    "pico_modelo (sem)": {k: v["sem_pico_mod"] for k, v in resultados.items()},
    "total_obs": {k: v["obs"].sum() for k, v in resultados.items()},
    "total_modelo": {k: v["sim"].sum() for k, v in resultados.items()},
}).round(2)
tab["erro_pico (sem)"] = (tab["pico_modelo (sem)"] - tab["pico_obs (sem)"]).round(1)   # + = modelo atrasado
print(tab.to_string())

# --- 7.1 Painel: modelo x dados em cada temporada (grade 2x5 = 10 temporadas) ---
nomes = list(resultados)
fig, axs = plt.subplots(2, 5, figsize=(16, 6), sharex=True)
for ax, nome in zip(axs.ravel(), nomes):
    r = resultados[nome]
    ax.plot(r["obs"], "o", ms=3, color="crimson", label="dados")
    ax.plot(r["sim"], "-", color="navy", label="SIR (RK4)")
    ax.axvline(r["sem_pico_mod"], color="green", ls="--", lw=1)     # pico previsto
    ax.set_title(f"{nome}  R²={r['r2']:.2f}", fontsize=10)
axs[0, 0].legend(fontsize=8)
fig.supxlabel("Semana da temporada (0 = SE 40)"); fig.supylabel("Casos por semana")
fig.suptitle("Modelo calibrado (azul) × dados (pontos). Linha verde = pico previsto pela bisseção")
plt.tight_layout(); plt.show()

# --- 7.2 Semana do pico: observado x modelo ------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.5))
x = np.arange(len(nomes))
ax.bar(x - 0.2, tab["pico_obs (sem)"], 0.4, label="Observado", color="crimson", alpha=0.8)
ax.bar(x + 0.2, tab["pico_modelo (sem)"], 0.4, label="Modelo (bisseção)", color="navy", alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels(nomes, rotation=45)
ax.set_ylabel("Semana do pico (0 = SE 40)"); ax.set_title("Semana do pico: observado × modelo"); ax.legend()
plt.tight_layout(); plt.show()
print(f"Erro absoluto médio do pico: {tab['erro_pico (sem)'].abs().mean():.1f} semanas")

# --- 7.3 Sensibilidade ao valor de gamma ---------------------------------------
# Repete a calibração com outros períodos infecciosos (1/gamma) e verifica
# se o R² e o erro do pico mudam muito.
gammas_teste = [0.25, 0.5, 1.0]
linhas = []
for g in gammas_teste:
    r2s, erros = [], []
    for nome, t in temporadas.items():
        r = calibrar(t, gamma=g)
        N_ef = r["rho"] * r["pop"]
        sem_mod, _ = semana_do_pico(r["beta"], g, N_ef, [N_ef - r["I0"], r["I0"], 0.0], r["n"])
        r2s.append(r["r2"]); erros.append(abs(sem_mod - np.argmax(r["obs"])))
    linhas.append({"gamma (1/sem)": g, "período infeccioso (sem)": round(1 / g, 1),
                   "R2 médio": round(np.mean(r2s), 2), "erro médio do pico (sem)": round(np.nanmean(erros), 1)})
print(pd.DataFrame(linhas).to_string(index=False))

# --- 7.4 R0 calibrado x clima da fase inicial ------------------------------------
# Clima médio nas primeiras 24 semanas da temporada (aprox. SE40 a SE11),
# fase em que a epidemia ainda está crescendo.
clima_pv = pd.DataFrame({
    "temp": {n: temporadas[n].loc[:23, "tempmed"].mean() for n in nomes},
    "umid": {n: temporadas[n].loc[:23, "umidmed"].mean() for n in nomes}})

fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, col, rot in zip(axs, ["temp", "umid"], ["Temperatura média (°C), SE40 a SE11", "Umidade média (%), SE40 a SE11"]):
    ax.scatter(clima_pv[col], tab["R0"], color="navy")
    for n in nomes:                                           # rótulo de cada ponto com o nome da temporada
        ax.annotate(n, (clima_pv.loc[n, col], tab.loc[n, "R0"]), fontsize=8, xytext=(3, 3), textcoords="offset points")
    rho_s, p = spearmanr(clima_pv[col], tab["R0"])            # correlação e p-valor (só 10 pontos!)
    ax.set_xlabel(rot); ax.set_ylabel("R0 calibrado"); ax.set_title(f"Spearman = {rho_s:.2f} (p = {p:.2f})")
plt.tight_layout(); plt.show()


# =============================================================================
# 8. CENÁRIOS DE INTERVENÇÃO
# =============================================================================
def simular_cenario(r, t_int, reducao):
    """Simula a temporada com uma intervenção que reduz beta a partir de t_int.

    r        : dicionário de resultados da calibração (beta, rho, gamma, ...)
    t_int    : semana em que a intervenção começa (use um valor enorme p/ "sem ação")
    reducao  : fração de redução de beta (0.20 = -20%)
    Retorna (novos casos por semana, pico semanal, total de casos).
    """
    N_ef = r["rho"] * r["pop"]
    y0 = [N_ef - r["I0"], r["I0"], 0.0]
    # beta "degrau": valor original antes de t_int, reduzido depois
    beta_fun = lambda t: r["beta"] if t < t_int else r["beta"] * (1 - reducao)
    _, Y = rk4(y0, beta_fun, r["gamma"], N_ef, r["n"], H_FINO)
    S_sem = Y[::int(round(1 / H_FINO)), 0]
    novos = -np.diff(S_sem)
    return novos, novos.max(), S_sem[0] - S_sem[-1]

r = resultados[TEMPORADA_DEMO]
t_pico = r["sem_pico_mod"]                                       # pico previsto pelo modelo
base, pico_base, total_base = simular_cenario(r, t_int=1e9, reducao=0)   # cenário base: sem ação

# Testa agir 16, 12, 8, 4 e 0 semanas antes do pico previsto
antecedencias = [16, 12, 8, 4, 0]
linhas, curvas = [], {}
for a in antecedencias:
    t_int = max(0.0, t_pico - a)                                 # não permite início antes da semana 0
    novos, pico, total = simular_cenario(r, t_int, REDUCAO_BETA)
    curvas[a] = novos
    linhas.append({"agir (sem. antes do pico)": a, "semana da ação": round(t_int, 1),
                   "redução do pico (%)": round(100 * (1 - pico / pico_base), 1),
                   "redução do total (%)": round(100 * (1 - total / total_base), 1)})
tab_cen = pd.DataFrame(linhas)
print(f"Temporada {TEMPORADA_DEMO}: pico previsto na semana {t_pico:.1f}; "
      f"pico sem ação = {pico_base:,.0f} casos/semana; total sem ação = {total_base:,.0f} casos\n")
print(tab_cen.to_string(index=False))

# Gráficos: curvas por cenário (esquerda) e redução do total (direita)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
axs[0].plot(base, "k-", lw=2.5, label="Sem ação")
for a in [12, 8, 4]:
    axs[0].plot(curvas[a], "--", label=f"Ação {a} sem. antes do pico")
axs[0].set_xlabel("Semana da temporada"); axs[0].set_ylabel("Novos casos por semana")
axs[0].set_title(f"Efeito de reduzir β em {REDUCAO_BETA*100:.0f}%"); axs[0].legend()
axs[1].bar([str(a) for a in antecedencias], tab_cen["redução do total (%)"], color="seagreen")
axs[1].set_xlabel("Semanas de antecedência da ação"); axs[1].set_ylabel("Redução do total de casos (%)")
axs[1].set_title("Quanto antes, maior o efeito")
plt.tight_layout(); plt.show()
