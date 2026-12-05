"""
Dyna-Q e Dyna-Q+ em labirintos que mudam (Sutton & Barto, 2018, § 8.2-8.3).

Implementacao didatica do zero dos dois ambientes da secao 8.3:
    bloqueio  (Fig. 8.4)  o caminho otimo fecha no passo 1000 e abre outro lado
    atalho    (Fig. 8.5)  o caminho antigo segue valido, mas abre um atalho em 3000

Metodos suportados (todos sobre o mesmo esqueleto tabular de Q-learning):
    q_learning   n = 0 passos de planejamento (apenas experiencia real)
    dyna_q       n > 0 passos de planejamento, sem bonus (kappa = 0)
    dyna_q_plus  n > 0 passos de planejamento, com bonus kappa * sqrt(tau)

Notacao alinhada ao glossario da disciplina:
    Q[s, a]  estimativa de q*(s, a)
    R_{t+1}  recompensa obtida apos executar A_t em S_t
    alfa     taxa de aprendizado (alpha)
    gamma    fator de desconto
    eps      probabilidade de exploracao (epsilon)
    kappa    peso do bonus de exploracao no planejamento
    tau      passos decorridos desde a ultima visita real ao par (s, a)

Requer numpy. Pode ser importado pelos scripts de experimento ou rodado direto.

Usar:
    python dyna_q_plus.py
    python dyna_q_plus.py --cenario atalho --passos 6000 --kappa 1e-3
    python dyna_q_plus.py --cenario bloqueio --passos 3000 --execucoes 10
"""

import argparse

import numpy as np

# Acoes: 0=cima, 1=baixo, 2=esquerda, 3=direita
ACOES = ((-1, 0), (1, 0), (0, -1), (0, 1))
NUM_ACOES = len(ACOES)

LINHAS = 6
COLUNAS = 9
NUM_ESTADOS = LINHAS * COLUNAS

ESTADO_INICIAL = (5, 3)
ESTADO_OBJETIVO = (0, 8)


def coord_para_indice(linha, coluna):
    return linha * COLUNAS + coluna


def indice_para_coord(s):
    return divmod(s, COLUNAS)


class LabirintoMudanca:
    """Grade 6x9 deterministica cuja parede na linha 3 muda em t = passo_mudanca."""

    def __init__(self, cenario="atalho", passo_mudanca=None):
        if cenario not in ("bloqueio", "atalho"):
            raise ValueError("cenario deve ser 'bloqueio' ou 'atalho'")
        self.cenario = cenario
        if passo_mudanca is None:
            self.passo_mudanca = 1000 if cenario == "bloqueio" else 3000
        else:
            self.passo_mudanca = passo_mudanca

        self.s_inicial = coord_para_indice(*ESTADO_INICIAL)
        self.s_objetivo = coord_para_indice(*ESTADO_OBJETIVO)

        if cenario == "bloqueio":
            # Fig. 8.4: abertura na direita (col 8) -> muda para esquerda (col 0)
            self.parede_antes = {(3, c) for c in range(0, 8)}
            self.parede_depois = {(3, c) for c in range(1, 9)}
        else:
            # Fig. 8.5: abertura na esquerda (col 0) -> abre tambem atalho na direita (col 8)
            self.parede_antes = {(3, c) for c in range(1, 9)}
            self.parede_depois = {(3, c) for c in range(1, 8)}

        self.estado = self.s_inicial

    def reiniciar(self):
        self.estado = self.s_inicial
        return self.estado

    def passo(self, a, t_global):
        """Executa A_t = a em S_t e devolve (S_{t+1}, R_{t+1}, terminou)."""
        parede = self.parede_antes if t_global < self.passo_mudanca else self.parede_depois
        lin, col = indice_para_coord(self.estado)
        dl, dc = ACOES[a]
        nlin = min(max(lin + dl, 0), LINHAS - 1)
        ncol = min(max(col + dc, 0), COLUNAS - 1)

        if (nlin, ncol) in parede:
            nlin, ncol = lin, col

        s_prox = coord_para_indice(nlin, ncol)
        terminou = s_prox == self.s_objetivo
        r_prox = 1.0 if terminou else 0.0  # R_{t+1}

        self.estado = self.s_inicial if terminou else s_prox
        return s_prox, r_prox, terminou


def escolha_gulosa(valores, rng):
    """argmax com empate desfeito por sorteio uniforme."""
    melhores = np.flatnonzero(valores == valores.max())
    return int(rng.choice(melhores))


def selecionar_acao(Q, s, eps, rng):
    """Politica eps-gulosa sobre Q[s, :]."""
    if rng.random() < eps:
        return int(rng.integers(0, NUM_ACOES))
    return escolha_gulosa(Q[s], rng)


def executar_uma_semente(metodo, cenario, passos, n_planejamento,
                         alfa, gamma, eps, kappa, rng, passo_mudanca=None):
    """Roda uma execucao e devolve o vetor de recompensa acumulada por passo."""
    if metodo not in ("q_learning", "dyna_q", "dyna_q_plus"):
        raise ValueError("metodo deve ser 'q_learning', 'dyna_q' ou 'dyna_q_plus'")

    env = LabirintoMudanca(cenario=cenario, passo_mudanca=passo_mudanca)
    s = env.reiniciar()

    Q = np.zeros((NUM_ESTADOS, NUM_ACOES), dtype=float)
    # modelo[s][a] = (R_{t+1}, S_{t+1}, terminou)
    modelo = {}
    estados_visitados = []
    # instante t da ultima visita real ao par (s, a)
    ultimo_acesso = np.zeros((NUM_ESTADOS, NUM_ACOES), dtype=int)

    n_plan = 0 if metodo == "q_learning" else n_planejamento
    kappa_efetivo = kappa if metodo == "dyna_q_plus" else 0.0

    rec_acumulada = np.zeros(passos, dtype=float)
    total = 0.0

    for t in range(1, passos + 1):
        # 1. Interacao real com o ambiente
        a = selecionar_acao(Q, s, eps, rng)
        s_prox, r_prox, terminou = env.passo(a, t_global=t - 1)

        # 2. Aprendizado direto (Q-learning, sem bonus de exploracao)
        alvo_real = r_prox + gamma * (1.0 - float(terminou)) * Q[s_prox].max()
        Q[s, a] += alfa * (alvo_real - Q[s, a])

        # 3. Atualizacao do modelo tabular
        if s not in modelo:
            estados_visitados.append(s)
            if metodo == "dyna_q_plus":
                # S&B § 8.3: acoes nunca tentadas em s entram no modelo levando a s com R = 0
                modelo[s] = {act: (0.0, s, False) for act in range(NUM_ACOES)}
            else:
                modelo[s] = {}

        modelo[s][a] = (r_prox, s_prox, terminou)
        ultimo_acesso[s, a] = t

        # 4. Planejamento: n atualizacoes simuladas a partir do modelo
        if n_plan > 0 and estados_visitados:
            n_vis = len(estados_visitados)
            for _ in range(n_plan):
                s_sim = estados_visitados[int(rng.integers(0, n_vis))]
                acoes_disp = list(modelo[s_sim].keys())
                a_sim = acoes_disp[int(rng.integers(0, len(acoes_disp)))]
                r_sim, s_sim_prox, term_sim = modelo[s_sim][a_sim]

                if kappa_efetivo > 0.0:
                    tau = t - ultimo_acesso[s_sim, a_sim]
                    r_plan = r_sim + kappa_efetivo * np.sqrt(tau)
                else:
                    r_plan = r_sim

                alvo_sim = r_plan + gamma * (1.0 - float(term_sim)) * Q[s_sim_prox].max()
                Q[s_sim, a_sim] += alfa * (alvo_sim - Q[s_sim, a_sim])

        total += r_prox
        rec_acumulada[t - 1] = total
        s = env.s_inicial if terminou else s_prox

    return rec_acumulada


def executar_experimento(metodo, cenario="atalho", execucoes=20, passos=6000,
                         n_planejamento=50, alfa=1.0, gamma=0.95, eps=0.1,
                         kappa=1e-3, semente=20250824, passo_mudanca=None):
    """Roda varias sementes independentes e devolve matriz (execucoes, passos)."""
    rng = np.random.default_rng(semente)
    matriz = np.zeros((execucoes, passos), dtype=float)
    for i in range(execucoes):
        matriz[i] = executar_uma_semente(
            metodo=metodo,
            cenario=cenario,
            passos=passos,
            n_planejamento=n_planejamento,
            alfa=alfa,
            gamma=gamma,
            eps=eps,
            kappa=kappa,
            rng=rng,
            passo_mudanca=passo_mudanca,
        )
    return matriz


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cenario", choices=("bloqueio", "atalho"), default="atalho")
    ap.add_argument("--execucoes", type=int, default=10)
    ap.add_argument("--passos", type=int, default=None,
                    help="padrao: 3000 (bloqueio) ou 6000 (atalho)")
    ap.add_argument("--n", type=int, default=50, help="passos de planejamento por passo real")
    ap.add_argument("--alfa", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--kappa", type=float, default=1e-3)
    ap.add_argument("--semente", type=int, default=20250824)
    args = ap.parse_args()

    passos = args.passos if args.passos is not None else (3000 if args.cenario == "bloqueio" else 6000)

    print(f"cenario: {args.cenario} · {args.execucoes} execucoes · {passos} passos "
          f"· n = {args.n} · alfa = {args.alfa:g} · gamma = {args.gamma:g} "
          f"· eps = {args.eps:g} · kappa = {args.kappa:g}")
    print()
    print(f"{'metodo':<22} {'rec. acumulada final (media +/- dp)':>36}")
    print("-" * 60)

    for metodo, rotulo in (
        ("q_learning", "Q-learning (n = 0)"),
        ("dyna_q", f"Dyna-Q (n = {args.n})"),
        ("dyna_q_plus", f"Dyna-Q+ (kappa = {args.kappa:g})"),
    ):
        matriz = executar_experimento(
            metodo=metodo,
            cenario=args.cenario,
            execucoes=args.execucoes,
            passos=passos,
            n_planejamento=args.n,
            alfa=args.alfa,
            gamma=args.gamma,
            eps=args.eps,
            kappa=args.kappa,
            semente=args.semente,
        )
        finais = matriz[:, -1]
        print(f"{rotulo:<22} {finais.mean():>24.1f} +/- {finais.std():<7.1f}")


if __name__ == "__main__":
    main()