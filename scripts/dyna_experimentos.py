"""
Duelos principais do Dyna-Q+: labirinto com bloqueio e labirinto com atalho.

Reproduz os experimentos das figuras 8.4 e 8.5 do Sutton & Barto (2018, § 8.3),
adicionando Q-learning (n = 0) como linha de base sem planejamento e exibindo
media +/- desvio padrao ao longo de multiplas sementes.

Salva as figuras em ../media/dyna_bloqueio.png e ../media/dyna_atalho.png.

Requer numpy (matplotlib apenas para as figuras).

Usar:
    python dyna_experimentos.py
    python dyna_experimentos.py --cenarios atalho --execucoes 30
    python dyna_experimentos.py --sem-figura
"""

import argparse
from pathlib import Path

import numpy as np

try:
    from dyna_q_plus import executar_experimento
except ImportError:
    raise SystemExit(
        "dyna_experimentos.py precisa de dyna_q_plus.py na mesma pasta.\n"
        "Entre em scripts/ e rode de la."
    )

MEDIA_DIR = Path(__file__).resolve().parent.parent / "media"

CONFIG_CENARIOS = {
    "bloqueio": {
        "passos": 3000,
        "passo_mudanca": 1000,
        "titulo": "Labirinto com bloqueio (S&B Fig. 8.4) — o caminho otimo fecha em t = 1000",
        "arquivo": "dyna_bloqueio.png",
    },
    "atalho": {
        "passos": 6000,
        "passo_mudanca": 3000,
        "titulo": "Labirinto com atalho (S&B Fig. 8.5) — novo atalho abre em t = 3000",
        "arquivo": "dyna_atalho.png",
    },
}


def rodar_cenario(cenario, args):
    cfg = CONFIG_CENARIOS[cenario]
    passos = cfg["passos"]
    passo_mudanca = cfg["passo_mudanca"]

    metodos = [
        ("q_learning", "Q-learning (n = 0)", "#6d7a88"),
        ("dyna_q", f"Dyna-Q (n = {args.n}, kappa = 0)", "#0d6e7d"),
        ("dyna_q_plus", f"Dyna-Q+ (n = {args.n}, kappa = {args.kappa:g})", "#5645b8"),
    ]

    print(f"=== Cenario: {cenario} ({args.execucoes} sementes · {passos} passos · mudanca em t = {passo_mudanca}) ===")
    print(f"{'metodo':<34} {'antes da mudanca':>18} {'final':>18} {'ganho apos mudanca':>20}")
    print("-" * 94)

    resultados = []
    for chave, rotulo, cor in metodos:
        matriz = executar_experimento(
            metodo=chave,
            cenario=cenario,
            execucoes=args.execucoes,
            passos=passos,
            n_planejamento=args.n,
            alfa=args.alfa,
            gamma=args.gamma,
            eps=args.eps,
            kappa=args.kappa,
            semente=args.semente,
            passo_mudanca=passo_mudanca,
        )
        media = matriz.mean(axis=0)
        dp = matriz.std(axis=0)
        antes = matriz[:, passo_mudanca - 1]
        final = matriz[:, -1]
        ganho = final - antes

        print(f"{rotulo:<34} {antes.mean():>10.1f} +/- {antes.std():<4.1f} "
              f"{final.mean():>10.1f} +/- {final.std():<4.1f} "
              f"{ganho.mean():>12.1f} +/- {ganho.std():<4.1f}")
        resultados.append((rotulo, cor, media, dp))

    print()

    if args.sem_figura:
        return

    import matplotlib.pyplot as plt

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    x = np.arange(1, passos + 1)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for rotulo, cor, media, dp in resultados:
        ax.plot(x, media, lw=1.6, color=cor, label=rotulo)
        ax.fill_between(x, media - dp, media + dp, color=cor, alpha=0.16)

    ax.axvline(passo_mudanca, color="#9d332e", ls="--", lw=1.1,
               label=f"mudanca no ambiente (t = {passo_mudanca})")

    ax.set_xlabel("passos de interacao com o ambiente (t)")
    ax.set_ylabel("recompensa acumulada")
    ax.set_title(cfg["titulo"], fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    destino = MEDIA_DIR / cfg["arquivo"]
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    print(f"figura salva em {destino}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cenarios", nargs="+", default=["bloqueio", "atalho"],
                    choices=("bloqueio", "atalho"))
    ap.add_argument("--execucoes", type=int, default=20)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--alfa", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--kappa", type=float, default=1e-3)
    ap.add_argument("--semente", type=int, default=20250824)
    ap.add_argument("--sem-figura", action="store_true")
    args = ap.parse_args()

    for cenario in args.cenarios:
        rodar_cenario(cenario, args)


if __name__ == "__main__":
    main()