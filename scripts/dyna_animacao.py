"""
Animacao comparativa (GIF) de Dyna-Q vs Dyna-Q+ na grade 6x9 (S&B § 8.3).

Gera um GIF sincronizado mostrando, quadro a quadro:
  - Topo: labirinto 6x9 com mapa de calor de max_a Q(s, a) e setas da politica
    gulosa para Dyna-Q (esquerda) e Dyna-Q+ (direita).
  - Base: curva de recompensa acumulada evoluindo em tempo real, com a linha
    tracejada marcando o instante da mudanca no ambiente.

Salva o GIF em ../media/dyna_<cenario>.gif.

Requer numpy, matplotlib e pillow.

Usar:
    python dyna_animacao.py
    python dyna_animacao.py --cenario bloqueio --passos 3000
    python dyna_animacao.py --cenario atalho --intervalo 100 --fps 8
"""

import argparse
from pathlib import Path

import numpy as np

try:
    from dyna_q_plus import (
        ACOES,
        COLUNAS,
        ESTADO_INICIAL,
        ESTADO_OBJETIVO,
        LINHAS,
        NUM_ACOES,
        NUM_ESTADOS,
        LabirintoMudanca,
        indice_para_coord,
        selecionar_acao,
    )
except ImportError:
    raise SystemExit(
        "dyna_animacao.py precisa de dyna_q_plus.py na mesma pasta.\n"
        "Entre em scripts/ e rode de la."
    )

MEDIA_DIR = Path(__file__).resolve().parent.parent / "media"


def rodar_com_snapshots(metodo, cenario, passos, n_planejamento,
                        alfa, gamma, eps, kappa, semente,
                        passo_mudanca, intervalo):
    """Roda uma semente e guarda snapshots de Q nos passos multiplos de intervalo."""
    rng = np.random.default_rng(semente)
    env = LabirintoMudanca(cenario=cenario, passo_mudanca=passo_mudanca)
    s = env.reiniciar()

    Q = np.zeros((NUM_ESTADOS, NUM_ACOES), dtype=float)
    modelo = {}
    estados_visitados = []
    ultimo_acesso = np.zeros((NUM_ESTADOS, NUM_ACOES), dtype=int)

    kappa_efetivo = kappa if metodo == "dyna_q_plus" else 0.0
    rec_acumulada = np.zeros(passos, dtype=float)
    total = 0.0

    snapshots = []

    for t in range(1, passos + 1):
        a = selecionar_acao(Q, s, eps, rng)
        s_prox, r_prox, terminou = env.passo(a, t_global=t - 1)

        alvo_real = r_prox + gamma * (1.0 - float(terminou)) * Q[s_prox].max()
        Q[s, a] += alfa * (alvo_real - Q[s, a])

        if s not in modelo:
            estados_visitados.append(s)
            if metodo == "dyna_q_plus":
                modelo[s] = {act: (0.0, s, False) for act in range(NUM_ACOES)}
            else:
                modelo[s] = {}

        modelo[s][a] = (r_prox, s_prox, terminou)
        ultimo_acesso[s, a] = t

        if n_planejamento > 0 and estados_visitados:
            n_vis = len(estados_visitados)
            for _ in range(n_planejamento):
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

        if t == 1 or t % intervalo == 0 or t == passos:
            snapshots.append((t, Q.copy()))

    return env, rec_acumulada, snapshots


def desenhar_grade(ax, Q, parede, titulo):
    """Desenha o labirinto 6x9 com mapa de calor de max_a Q(s,a) e setas gulosas."""
    ax.clear()
    grade_v = np.zeros((LINHAS, COLUNAS), dtype=float)
    for s in range(NUM_ESTADOS):
        lin, col = indice_para_coord(s)
        grade_v[lin, col] = Q[s].max()

    ax.imshow(grade_v, cmap="Purples", vmin=0.0, vmax=1.0, origin="upper")

    # Grade fina entre celulas
    ax.set_xticks(np.arange(-0.5, COLUNAS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, LINHAS, 1), minor=True)
    ax.grid(which="minor", color="#d5dae1", linestyle="-", linewidth=0.7)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

    # Paredes
    for lin, col in parede:
        ax.add_patch(
            plt.Rectangle((col - 0.5, lin - 0.5), 1.0, 1.0, facecolor="#28323c", edgecolor="#141a20")
        )

    # Setas da politica gulosa (apenas onde ha diferenca aprendida entre acoes)
    for s in range(NUM_ESTADOS):
        lin, col = indice_para_coord(s)
        if (lin, col) in parede or (lin, col) == ESTADO_OBJETIVO:
            continue
        if Q[s].max() - Q[s].min() > 1e-6:
            melhor_a = int(np.argmax(Q[s]))
            dl, dc = ACOES[melhor_a]
            dx, dy = dc * 0.34, dl * 0.34
            cor_seta = "#ffffff" if grade_v[lin, col] > 0.55 else "#141a20"
            ax.arrow(
                col - dx * 0.45,
                lin - dy * 0.45,
                dx,
                dy,
                head_width=0.18,
                head_length=0.16,
                fc=cor_seta,
                ec=cor_seta,
                lw=1.1,
                length_includes_head=True,
            )

    # Marcadores de inicio (S) e objetivo (G)
    si, sj = ESTADO_INICIAL
    gi, gj = ESTADO_OBJETIVO
    ax.text(sj, si, "S", ha="center", va="center", fontsize=10, fontweight="bold",
            color="#0d6e7d", bbox=dict(boxstyle="round,pad=0.18", fc="#dfeef0", ec="#0d6e7d", lw=0.8))
    ax.text(gj, gi, "G", ha="center", va="center", fontsize=10, fontweight="bold",
            color="#a8620a", bbox=dict(boxstyle="round,pad=0.18", fc="#f6ecdd", ec="#a8620a", lw=0.8))

    ax.set_title(titulo, fontsize=10.5, pad=6)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cenario", choices=("bloqueio", "atalho"), default="atalho")
    ap.add_argument("--passos", type=int, default=None,
                    help="padrao: 3000 (bloqueio) ou 6000 (atalho)")
    ap.add_argument("--intervalo", type=int, default=100,
                    help="passos entre quadros da animacao")
    ap.add_argument("--fps", type=int, default=8, help="quadros por segundo no GIF")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--alfa", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--kappa", type=float, default=1e-3)
    ap.add_argument("--semente", type=int, default=20250824)
    args = ap.parse_args()

    passos = args.passos if args.passos is not None else (3000 if args.cenario == "bloqueio" else 6000)
    passo_mudanca = 1000 if args.cenario == "bloqueio" else 3000

    print(f"simulando {args.cenario} ({passos} passos, 1 semente = {args.semente})...")
    env, rec_dq, snaps_dq = rodar_com_snapshots(
        "dyna_q", args.cenario, passos, args.n, args.alfa, args.gamma,
        args.eps, 0.0, args.semente, passo_mudanca, args.intervalo,
    )
    _, rec_dqp, snaps_dqp = rodar_com_snapshots(
        "dyna_q_plus", args.cenario, passos, args.n, args.alfa, args.gamma,
        args.eps, args.kappa, args.semente, passo_mudanca, args.intervalo,
    )

    import matplotlib
    matplotlib.use("Agg")
    global plt
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig = plt.figure(figsize=(10, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.32, wspace=0.12)
    ax_dq = fig.add_subplot(gs[0, 0])
    ax_dqp = fig.add_subplot(gs[0, 1])
    ax_curva = fig.add_subplot(gs[1, :])

    y_max = max(rec_dq[-1], rec_dqp[-1]) * 1.08
    x_full = np.arange(1, passos + 1)

    def atualizar(idx):
        t, Q_dq = snaps_dq[idx]
        _, Q_dqp = snaps_dqp[idx]
        parede = env.parede_antes if t <= passo_mudanca else env.parede_depois
        fase = "ANTES da mudanca" if t <= passo_mudanca else "APOS a mudanca"

        desenhar_grade(ax_dq, Q_dq, parede, f"Dyna-Q (kappa = 0)  |  rec = {rec_dq[t - 1]:.0f}")
        desenhar_grade(ax_dqp, Q_dqp, parede, f"Dyna-Q+ (kappa = {args.kappa:g})  |  rec = {rec_dqp[t - 1]:.0f}")

        ax_curva.clear()
        ax_curva.plot(x_full[:t], rec_dq[:t], color="#0d6e7d", lw=1.8, label="Dyna-Q (kappa = 0)")
        ax_curva.plot(x_full[:t], rec_dqp[:t], color="#5645b8", lw=1.8, label=f"Dyna-Q+ (kappa = {args.kappa:g})")
        ax_curva.axvline(passo_mudanca, color="#9d332e", ls="--", lw=1.1,
                         label=f"mudanca no ambiente (t = {passo_mudanca})")
        ax_curva.set_xlim(1, passos)
        ax_curva.set_ylim(0, y_max)
        ax_curva.set_xlabel("passos de interacao com o ambiente (t)")
        ax_curva.set_ylabel("recompensa acumulada")
        ax_curva.legend(frameon=False, loc="upper left", fontsize=8.5)
        ax_curva.spines[["top", "right"]].set_visible(False)

        fig.suptitle(f"Labirinto com {args.cenario}  ·  t = {t} / {passos}  ({fase})",
                     fontsize=11.5, fontweight="bold")

    ani = FuncAnimation(fig, atualizar, frames=len(snaps_dq), interval=1000 // args.fps)

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    destino = MEDIA_DIR / f"dyna_{args.cenario}.gif"
    print(f"gerando GIF ({len(snaps_dq)} quadros a {args.fps} fps)...")
    ani.save(destino, writer=PillowWriter(fps=args.fps), dpi=110)
    plt.close(fig)
    print(f"animacao salva em {destino}")


if __name__ == "__main__":
    main()