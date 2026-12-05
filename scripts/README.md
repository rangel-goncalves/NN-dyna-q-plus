# Scripts — Dyna-Q+ e ambientes que mudam

Quatro scripts baseados em `numpy` (`matplotlib` é usado apenas para gerar as figuras em `../media/`, podendo ser dispensado com `--sem-figura` nos scripts de experimento; `pillow` é usado para exportar os GIFs em `dyna_animacao.py`).

| Script | Para quê | Referência em Sutton & Barto |
|---|---|---|
| [`dyna_q_plus.py`](./dyna_q_plus.py) | Implementação do zero dos ambientes e dos agentes (Q-learning, Dyna-Q e Dyna-Q+) | § 8.2–8.3 |
| [`dyna_experimentos.py`](./dyna_experimentos.py) | Duelos no labirinto com bloqueio e no labirinto com atalho (20 sementes, média e desvio padrão) | Figs. 8.4 e 8.5 |
| [`dyna_varredura.py`](./dyna_varredura.py) | Estudo de sensibilidade do parâmetro `kappa` no labirinto com atalho | § 8.3 |
| [`dyna_animacao.py`](./dyna_animacao.py) | GIF comparativo lado a lado com mapa de calor de $\max_a Q(s, a)$ e setas da política | § 8.3 |

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux/macOS:          source .venv/bin/activate
pip install -r ../requirements.txt
```

Os scripts de experimento e animação importam as funções de `dyna_q_plus.py`, portanto **rode os comandos a partir desta pasta (`scripts/`)**.

## 1. Execução rápida pelo módulo principal

```bash
python dyna_q_plus.py
python dyna_q_plus.py --cenario bloqueio --passos 3000 --execucoes 10
python dyna_q_plus.py --cenario atalho --passos 6000 --kappa 1e-3
```

Roda os três agentes (Q-learning com `n = 0`, Dyna-Q com `kappa = 0` e Dyna-Q+) com a mesma sequência de sementes e imprime a recompensa acumulada final no terminal.

## 2. Duelos principais: bloqueio e atalho

```bash
python dyna_experimentos.py
python dyna_experimentos.py --cenarios atalho --execucoes 30
python dyna_experimentos.py --sem-figura
```

Salva `../media/dyna_bloqueio.png` e `../media/dyna_atalho.png` com média e faixa de $\pm 1$ desvio padrão em 20 sementes.

O que esperar com os parâmetros padrão (`n = 50`, `alfa = 1.0`, `gamma = 0.95`, `eps = 0.1`, `kappa = 1e-3`, `20` sementes, semente `20250824`):

| Cenário | Método | Recompensa acumulada final | Ganho após a mudança |
|---|---|---:|---:|
| Bloqueio (3000 passos) | Q-learning (`n = 0`) | $6{,}0 \pm 2{,}1$ | $3{,}2 \pm 1{,}6$ |
| Bloqueio (3000 passos) | Dyna-Q (`kappa = 0`) | $72{,}5 \pm 36{,}1$ | $28{,}8 \pm 39{,}6$ |
| Bloqueio (3000 passos) | Dyna-Q+ (`kappa = 1e-3`) | $162{,}9 \pm 5{,}0$ | $92{,}3 \pm 2{,}3$ |
| Atalho (6000 passos) | Q-learning (`n = 0`) | $116{,}2 \pm 60{,}8$ | $111{,}0 \pm 60{,}2$ |
| Atalho (6000 passos) | Dyna-Q (`kappa = 0`) | $283{,}9 \pm 29{,}6$ | $165{,}2 \pm 2{,}4$ |
| Atalho (6000 passos) | Dyna-Q+ (`kappa = 1e-3`) | $364{,}1 \pm 8{,}8$ | $227{,}3 \pm 6{,}2$ |

Dois comportamentos para observar nas figuras:

* No **bloqueio**, a linha tracejada em $t = 1000$ gera um patamar plano nos métodos *model-based*, mas o Dyna-Q+ retoma a inclinação positiva mais cedo e com variância muito menor entre sementes.
* No **atalho**, após $t = 3000$, o Dyna-Q mantém a mesma inclinação (preso ao caminho longo), enquanto o Dyna-Q+ aumenta claramente a inclinação da curva ao descobrir o atalho.

## 3. Varredura do hiperparâmetro `kappa`

```bash
python dyna_varredura.py
python dyna_varredura.py --execucoes 30 --n 50
python dyna_varredura.py --sem-figura
```

Varre `kappa` de `0` (linha de base Dyna-Q) até `0.1` no labirinto com atalho e salva `../media/dyna_varredura.png`.

O que esperar com os parâmetros padrão (`20` sementes, `6000` passos):

* `kappa = 0` (Dyna-Q): $283{,}9 \pm 29{,}6$.
* `kappa = 1e-5` e `1e-4`: $318{,}4 \pm 7{,}7$ (exploração inicial mais estável, mas bônus insuficiente para descobrir o atalho).
* `kappa = 1e-3`: pico em $364{,}1 \pm 8{,}8$ (descobre o atalho sem distorcer a política).
* `kappa >= 5e-3`: colapso para $6{,}5$–$7{,}0$, pois o bônus acumulado no planejamento supera a recompensa real do objetivo ($1{,}0$).

## 4. Animação da política (GIF)

```bash
python dyna_animacao.py
python dyna_animacao.py --cenario bloqueio --passos 3000
python dyna_animacao.py --cenario atalho --intervalo 100 --fps 8
```

Gera `../media/dyna_atalho.gif` (ou `../media/dyna_bloqueio.gif`) mostrando, quadro a quadro em uma semente fixa (`20250824`), o mapa de calor de $\max_a Q(s, a)$, as setas da política gulosa e a curva de recompensa acumulada sincronizada.

O que esperar: no cenário `atalho`, logo após $t = 3000$ a parede da coluna direita desaparece; no painel do Dyna-Q as setas continuam apontando para a esquerda até $t = 6000$, enquanto no painel do Dyna-Q+ elas se reorientam para o atalho à direita no momento em que a curva violeta se descola da curva azul.