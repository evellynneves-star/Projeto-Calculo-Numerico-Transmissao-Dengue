# Análise da Dengue com Modelo SIR

Documentação do script `codigo\\\\\\\_dengue\\\\\\\_sir.py`: proposta, funcionamento, funções e resultados gerados.

\---

## 1\. Proposta

O script analisa a série semanal de casos de dengue de uma cidade (por padrão, **São José dos Campos – SP**) entre 2015 e 2025 e responde a quatro perguntas:

1. **Quando** as epidemias acontecem? (sazonalidade e semana do pico)
2. **O clima** (temperatura e umidade) se relaciona com os casos? Com qual defasagem?
3. **Um modelo SIR simples** consegue reproduzir a forma das epidemias de cada temporada e prever a semana do pico?
4. **Agir mais cedo** reduz mais os casos? (simulação de intervenções que diminuem a taxa de transmissão)





O código também compara métodos numéricos (Euler × Runge-Kutta 4, retângulo × trapézio) e usa bisseção para encontrar o pico, medindo o erro de cada técnica.

\---

## 2\. Fonte dos dados

Os dados vêm do **InfoDengue** (`info.dengue.mat.br`), via API de alerta por cidade, em formato CSV.

|Origem|Condição|
|-|-|
|Arquivo local `dengue\\\\\\\_1-53.csv`|Usado se existir (funciona como cache)|
|API InfoDengue (`URL\\\\\\\_API`)|Baixado automaticamente se o arquivo não for encontrado|

Colunas utilizadas:

|Coluna|Significado|
|-|-|
|`data\\\\\\\_iniSE`|Data de início da semana epidemiológica|
|`SE`|Semana epidemiológica no formato `AAAASS` (ex.: `202340`)|
|`casos\\\\\\\_est`|Casos estimados (corrigidos por atraso de notificação)|
|`casos`|Casos notificados|
|`Rt`|Número reprodutivo efetivo estimado pelo InfoDengue|
|`pop`|População do município|
|`tempmed`, `tempmin`, `tempmax`|Temperatura média, mínima e máxima (°C)|
|`umidmed`, `umidmin`, `umidmax`|Umidade média, mínima e máxima (%)|

\---

## 3\. Visão geral do fluxo

```
Dados (CSV/API)
   │
   ▼
Limpeza e preparação ──► Divisão em temporadas (SE40 → SE39 do ano seguinte)
                              │
        ┌─────────────────────┼──────────────────────────┐
        ▼                     ▼                          ▼
 Análise exploratória   Métodos numéricos (teste)   Calibração do SIR
 (picos, sazonalidade,  Euler × RK4                 (beta, rho por temporada)
  correlação c/ clima)  retângulo × trapézio                │
                        bisseção                            ▼
                                                   Previsão do pico (bisseção)
                                                            │
                                    ┌───────────────────────┼───────────────┐
                                    ▼                       ▼               ▼
                           Modelo × dados         Sensibilidade a γ    R0 × clima
                                                            │
                                                            ▼
                                                 Cenários de intervenção
```

\---

## 4\. Conceitos usados

### 4.1 Temporada epidemiológica

A dengue tem pico no verão e, se a série fosse cortada em janeiro, cada epidemia ficaria dividida entre dois anos. Por isso o script define a **temporada como o período da SE40 de um ano até a semana anterior à SE40 do ano seguinte** (aproximadamente outubro a setembro). A coluna `sem` conta as semanas desde o início da temporada (`0 = SE40`).

### 4.2 Modelo SIR

Divide a população em três grupos: **S**uscetíveis, **I**nfectados e **R**ecuperados.

```
dS/dt = -β · S · I / N
dI/dt =  β · S · I / N − γ · I
dR/dt =  γ · I
```

|Símbolo|Significado|
|-|-|
|`β`|Taxa de transmissão (por semana)|
|`γ`|Taxa de recuperação; `1/γ` é o período infeccioso|
|`R0 = β/γ`|Nº médio de casos secundários gerados por um caso|
|`N`|População efetiva|
|`ρ` (rho)|Fração da população que participa da epidemia: `N = ρ · pop`|

O **novo caso semanal** é a queda de `S` ao longo da semana, ou seja, `-diff(S)` amostrado nas semanas inteiras. É essa grandeza que se compara com `casos\\\\\\\_est`.

### 4.3 Pico de novos casos

Os novos casos são `c(t) = β·S·I/N`. Derivando e igualando a zero:

```
dc/dt ∝ S·I · \\\\\\\[ β·(S − I)/N − γ ]
```

Logo, o pico ocorre quando `f(t) = β·(S − I)/N − γ = 0`. Esse instante vem **antes** do máximo de `I(t)`, e é por isso que a bisseção busca a raiz entre `0` e o instante do máximo de `I`.

### 4.4 Calibração

Com `γ` fixo (`GAMMA\\\\\\\_FIXO = 0.25`, ou seja, 4 semanas de período infeccioso), ajustam-se `β` e `ρ` por **mínimos quadrados** (`scipy.optimize.curve\\\\\\\_fit`). Dados de incidência sozinhos não permitem identificar `γ` junto com `β` e `ρ`, e por isso `γ` é fixado e depois testado na análise de sensibilidade.

A qualidade do ajuste é medida por `R² = 1 − SSE / SST`.

\---

## 5\. Parâmetros globais

|Constante|Valor|Função|
|-|-|-|
|`CAMINHO\\\\\\\_CSV`|`"dengue\\\\\\\_1-53.csv"`|Arquivo local de dados|
|`SE\\\\\\\_INICIO\\\\\\\_TEMPORADA`|`40`|Semana em que cada temporada começa|
|`H\\\\\\\_PASSO`|`0.25`|Passo do RK4 na calibração (semanas)|
|`H\\\\\\\_FINO`|`0.05`|Passo fino para integração, bisseção e cenários|
|`TOL\\\\\\\_BISSECAO`|`1e-4`|Largura do intervalo para parar a bisseção|
|`MAX\\\\\\\_IT\\\\\\\_BISSECAO`|`100`|Limite de iterações da bisseção|
|`GAMMA\\\\\\\_FIXO`|`0.25`|γ usado na calibração (1/semana)|
|`REDUCAO\\\\\\\_BETA`|`0.20`|Redução de β nos cenários de intervenção|
|`TEMPORADA\\\\\\\_DEMO`|`"2023/24"`|Temporada destacada nos gráficos e usada nos cenários|

\---

## 6\. Funções

### 6.1 Preparação dos dados

#### `montar\\\\\\\_temporadas(df)`

Divide a série em temporadas.

* **Entrada:** DataFrame com colunas `ano`, `se` e `data\\\\\\\_iniSE`.
* **Saída:** dicionário `{"2015/16": DataFrame, ...}`; cada DataFrame ganha a coluna `sem`.
* Temporadas incompletas (sem SE40 no início ou no fim) são descartadas.

### 6.2 Modelo SIR e integradores

#### `sir\\\\\\\_rhs(y, t, beta\\\\\\\_fun, gamma, N)`

Calcula o lado direito das equações, `\\\\\\\[dS/dt, dI/dt, dR/dt]`. Recebe `beta\\\\\\\_fun(t)` como função do tempo, o que permite `β` variável (usado nas intervenções).

#### `euler(y0, beta\\\\\\\_fun, gamma, N, T, h)`

Método de Euler explícito, **ordem 1**: `y(k+1) = y(k) + h·f(y(k))`. Retorna `(tempos, Y)`, com `Y` de formato `(n+1, 3)`.

#### `rk4(y0, beta\\\\\\\_fun, gamma, N, T, h)`

Runge-Kutta clássico, **ordem 4**. Combina quatro inclinações (`k1` a `k4`) por passo. Mesma interface do Euler, com erro muito menor para o mesmo `h`. É o integrador usado em todo o restante do script.

### 6.3 Calibração

#### `novos\\\\\\\_casos\\\\\\\_modelo(beta, gamma, rho, pop, I0, n\\\\\\\_sem, h=H\\\\\\\_PASSO)`

Simula o SIR com `N = ρ·pop` e devolve os novos casos por semana (`-diff(S)` nas semanas inteiras). É a função que o `curve\\\\\\\_fit` ajusta.

#### `calibrar(t, gamma=GAMMA\\\\\\\_FIXO)`

Ajusta `β` e `ρ` a uma temporada.

* Usa `I0 = max(casos da 1ª semana, 1)` como condição inicial.
* Testa **dois chutes iniciais** e fica com o de menor SSE.
* Limites: `β ∈ \\\\\\\[0.02, 10]`, `ρ ∈ \\\\\\\[0.001, 1]`.
* **Retorna** dicionário com `beta`, `gamma`, `rho`, `R0`, `r2`, `sim` (série simulada), `obs`, `pop`, `I0`, `n`.

### 6.4 Integração numérica

#### `retangulo(y, x)` e `trapezio(y, x)`

Regras de integração composta (ordem 1 e ordem 2, respectivamente). Aceitam pontos não uniformes. São usadas para integrar a taxa de infecção `β·S·I/N` e comparar com o valor exato `S(0) − S(T)`.

### 6.5 Detecção do pico

#### `semana\\\\\\\_do\\\\\\\_pico(beta, gamma, N\\\\\\\_ef, y0, T)`

Encontra por **bisseção** o instante do pico de novos casos (raiz de `f(t)`).

* Resolve o SIR com RK4 (`H\\\\\\\_FINO`) e interpola `S` e `I` para avaliar `f`.
* Intervalo de busca: `\\\\\\\[0, instante do máximo de I]`.
* **Retorna** `(instante, nº de iterações)`.
* Casos especiais: `f(0) ≤ 0` retorna `(0.0, 0)` (a epidemia já começa em queda); `f(b) > 0` retorna `(NaN, 0)` (não há mudança de sinal no intervalo).

### 6.6 Cenários

#### `simular\\\\\\\_cenario(r, t\\\\\\\_int, reducao)`

Simula a temporada com `β` reduzido a partir da semana `t\\\\\\\_int`.

* `β(t) = β` se `t < t\\\\\\\_int`; caso contrário `β·(1 − reducao)`.
* Para simular "sem ação", usa-se `t\\\\\\\_int = 1e9`.
* **Retorna** `(novos casos por semana, pico semanal, total de casos)`.

\---

## 7\. Etapas do script e saídas

|#|Etapa|Saída|
|-|-|-|
|1|Carga e limpeza|Mensagens de origem dos dados, nº de semanas, clima interpolado|
|2|Temporadas|Nº de semanas de cada temporada|
|3.1|Resumo dos picos|Tabela com SE do pico, data, casos, total e clima no pico; mediana da SE do pico|
|3.2|Curvas sobrepostas|Gráfico: casos (escala log) e curvas normalizadas pelo pico|
|3.3|Sazonalidade mensal|Gráfico: mediana de casos × temperatura por mês|
|3.4|Correlação defasada|Gráfico de Spearman × defasagem (0 a 16 semanas) para temperatura e umidade|
|3.5|Clima pré-pico|Tabela de temperatura e umidade na janela anterior ao pico|
|4.1|Convergência|Tabela de erros e ordens estimadas (Euler ≈ 1, RK4 ≈ 4); gráficos log-log|
|6.1|Retângulo × trapézio|Tabela de erros da integração|
|6.2|Validação da bisseção|Pico por bisseção × máximo direto na malha|
|7|Calibração por temporada|Tabela com `beta`, `rho`, `R0`, `R²`, picos e totais (observado × modelo)|
|7.1–7.2|Modelo × dados|Painel 2×5 de ajustes; barras da semana do pico (observado × modelo)|
|7.3|Sensibilidade a γ|Tabela de R² médio e erro do pico para γ = 0.25, 0.5 e 1.0|
|7.4|R0 × clima|Dispersão com correlação de Spearman e p-valor|
|8|Cenários|Tabela de redução de pico e total por antecedência da ação; gráficos|

\---

## 8\. Como executar

**Dependências:**

```bash
pip install numpy pandas matplotlib scipy
```

**Execução:**

```bash
python codigo\\\\\\\_dengue\\\\\\\_sir.py
```

* Se `dengue\\\\\\\_1-53.csv` estiver na mesma pasta, ele será lido. Caso contrário, é necessário acesso à internet para baixar da API.
* Para analisar outra cidade, troque o `geocode` na `URL\\\\\\\_API` (código IBGE do município).
* Os gráficos abrem em janelas sucessivas (`plt.show()`); feche cada uma para o script continuar.

\---

## 9\. Limitações e cuidados de interpretação

* **Modelo simplificado:** o SIR não representa vetor (mosquito), sorotipos, imunidade cruzada, sazonalidade de `β` nem as intervenções reais já em curso.
* **`γ` fixo:** `β` e `γ` ficam parcialmente confundidos; o `R0` depende do valor escolhido (ver a análise de sensibilidade).
* **`ρ` calibrado:** absorve incertezas como subnotificação e heterogeneidade espacial, e não deve ser lido literalmente como "fração suscetível".
* **Poucos dados:** a correlação entre `R0` e clima usa apenas \~10 pontos (uma por temporada), então o poder estatístico é baixo.
* **Cenários:** a intervenção é um degrau instantâneo e idealizado em `β`; os resultados indicam tendência, e não previsão operacional.
* **Casos estimados:** `casos\\\\\\\_est` já é uma estimativa corrigida pelo InfoDengue, e erros dessa correção se propagam para a calibração.
* **Estrutura do código:** o script depende de ordem de execução (variáveis globais como `temporadas`, `resultados`, `tab`).

\---

## 10\. Glossário

|Termo|Significado|
|-|-|
|**SE**|Semana epidemiológica|
|**SIR**|Modelo Suscetível–Infectado–Recuperado|
|**R0**|Número básico de reprodução (`β/γ`)|
|**Rt**|Número de reprodução efetivo ao longo do tempo|
|**RK4**|Runge-Kutta de 4ª ordem|
|**SSE**|Soma dos erros quadrados|
|**R²**|Coeficiente de determinação do ajuste|
|**Spearman**|Correlação de postos, robusta a outliers e relações não lineares|



