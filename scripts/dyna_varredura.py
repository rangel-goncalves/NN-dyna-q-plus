"""
Estudo do hiperparametro kappa no labirinto com atalho (S&B § 8.3).

Varre kappa desde 0 (Dyna-Q puro, linha de base) ate valores altos onde o bonus
kappa * sqrt(tau) distorce a politica e faz o agente abandonar o caminho otimo
para visitar celulas antigas.

Salva a figura em ../media/dyna_varredura.png.

Requer numpy (matplotlib apenas para a figura).

Usar:
    python dyna_varredura.py
    python dyna_varredura.py --execucoes 30 --n 50
    python dyna_varredura.py --sem-figura
"""

import argparse
from pathlib import Path

import numpy as np

try:
    from dyna_q_plus import executar_experimento
except ImportError:
    raise SystemExit(
        "dyna_varredura.py precisa de dyna_q_plus.py na mesma pasta.\n"
        "Entre em scripts/ e rode de la."
    )

MEDIA_DIR = Path(__file__).resolve().parent.parent / "media"
KAPPAS_PADRAO = [0.0, 1e-5, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kappas", nargs="+", type=float, default=KAPPAS_PADRAO)
    ap.add_argument("--execucoes", type=int, default=20)
    ap.add_argument("--passos", type=int, default=6000)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--alfa", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--semente", type=int, default=20250824)
    ap.add_argument("--sem-figura", action="store_true")
    args = ap.parse_args()

    print(f"varredura de kappa no labirinto com atalho · {args.execucoes} sementes "
          f"· {args.passos} passos · n = {args.n}")
    print()
    print(f"{'kappa':>10} {'metodo':<14} {'rec. acumulada final (media +/- dp)':>38}")
    print("-" * 66)

    medias, dps = [], []
    for k in args.kappas:
        metodo = "dyna_q" if k == 0.0 else "dyna_q_plus"
        matriz = executar_experimento(
            metodo=metodo,
            cenario="atalho",
            execucoes=args.execucoes,
            passos=args.passos,
            n_planejamento=args.n,
            alfa=args.alfa,
            gamma=args.gamma,
            eps=args.eps,
            kappa=k,
            semente=args.semente,
        )
        finais = matriz[:, -1]
        m, d = finais.mean(), finais.std()
        medias.append(m)
        dps.append(d)
        rot = "Dyna-Q" if k == 0.0 else "Dyna-Q+"
        print(f"{k:>10g} {rot:<14} {m:>26.1f} +/- {d:<7.1f}")

    melhor_idx = int(np.argmax(medias))
    print()
    print(f"melhor kappa: {args.kappas[melhor_idx]:g} "
          f"(recompensa acumulada final: {medias[melhor_idx]:.1f} +/- {dps[melhor_idx]:.1f})")

    if args.sem_figura:
        return

    import matplotlib.pyplot as plt

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    pos = np.arange(len(args.kappas))
    medias_arr = np.array(medias)
    dps_arr = np.array(dps)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(pos, medias_arr, marker="o", ms=5, lw=1.6, color="#5645b8", label="Dyna-Q+ (media)")
    ax.fill_between(pos, medias_arr - dps_arr, medias_arr + dps_arr,
                    color="#5645b8", alpha=0.18, label="desvio padrao")

    if 0.0 in args.kappas:
        idx0 = args.kappas.index(0.0)
        ax.axhline(medias_arr[idx0], color="#0d6e7d", ls="--", lw=1.1,
                   label="linha de base: Dyna-Q (kappa = 0)")

    ax.set_xticks(pos)
    ax.set_xticklabels([f"{k:g}" for k in args.kappas])
    ax.set_xlabel("parametro de bonus de exploracao (kappa)")
    ax.set_ylabel(f"recompensa acumulada em {args.passos} passos")
    ax.set_title("Varredura de kappa no labirinto com atalho — compromisso exploracao x explotacao", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    destino = MEDIA_DIR / "dyna_varredura.png"
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    print(f"figura salva em {destino}")


if __name__ == "__main__":
    main()