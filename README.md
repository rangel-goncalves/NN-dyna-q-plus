# Dyna-Q+ e ambientes que mudam

Autoria: Rangel · 2026.2 · PPGI071 Aprendizado por Reforço (UFAL)  
Referência: Sutton & Barto (2018), § 8.2–8.3

---

## Motivação

Na Aula 02, vimos que um *multi-armed bandit* cujas recompensas mudam ao longo do tempo quebra a média amostral: o passo $1/N$ congela estimativas antigas, exigindo um passo constante $\alpha$ para que o agente consiga esquecer o passado e acompanhar o ambiente. Quando devolvemos os estados e as transições ao problema — passando para Processos de Decisão de Markov (MDPs) —, a não-estacionariedade ganha uma camada mais sutil e mais perigosa.

Métodos *model-based* como o **Dyna-Q** (Sutton & Barto, 2018, § 8.2) aceleram drasticamente o aprendizado ao combinar interação real com planejamento sobre um modelo aprendido das transições e recompensas. Em vez de esperar dezenas de episódios reais para propagar uma recompensa de volta pelo labirinto, o agente simula transições na memória e atualiza sua função ação-valor $Q(s, a)$ várias vezes por passo real.

O problema aparece quando o ambiente muda depois que o modelo já foi aprendido. Se um caminho antes livre é bloqueado, o agente acaba descobrindo a mudança porque tenta atravessar o obstáculo na prática e corrige o modelo. O caso realmente difícil é o oposto: **quando o ambiente melhora** — por exemplo, quando um atalho mais curto se abre enquanto o caminho antigo continua funcionando. Como o modelo interno ainda diz que o atalho está bloqueado e a política atual já leva ao objetivo de forma estável, o Dyna-Q quase nunca revisita aquela região e permanece preso à solução subótima.

**A ideia central deste material** é que, em ambientes que mudam, um modelo aprendido envelhece; o **Dyna-Q+** resolve isso sem abandonar o planejamento, somando um bônus de exploração proporcional à raiz do tempo de ausência ($\kappa\sqrt{\tau}$) apenas às atualizações simuladas, de modo a incentivar o agente a revisitar transições esquecidas.

---

## Onde isto se encaixa

### 1. Classificação

* **Tabular (e não por aproximação):** o algoritmo mantém explicitamente uma tabela $Q(s, a)$ para os valores ação-estado, um dicionário $\text{Model}(s, a)$ para as transições observadas e um contador de tempo $\tau(s, a)$ para cada par estado-ação (Sutton & Barto, 2018, § 8.3).
* ***Model-based* (e não *model-free*):** além de atualizar $Q$ diretamente com a experiência real (aprendizado direto), o agente aprende um modelo do ambiente e o utiliza para gerar experiências simuladas (planejamento).
* ***Off-policy* (e não *on-policy*):** tanto a atualização direta quanto as atualizações de planejamento usam o operador $\max_a Q(S', a)$ do Q-learning, estimando o valor da política gulosa ótima enquanto o agente se comporta segundo uma política $\varepsilon$-gulosa.
* **Controle (e não apenas predição):** o objetivo não é estimar $v_\pi$ de uma política fixa, mas encontrar uma política que maximize o retorno esperado mesmo após alterações na dinâmica do ambiente.
* **Tarefa episódica:** nos labirintos da § 8.3 de Sutton & Barto (2018), cada episódio termina ao alcançar o estado objetivo e reinicia no estado inicial, embora o relógio global $t$ usado para medir o envelhecimento do modelo corra continuamente ao longo de todos os episódios.

### 2. Genealogia

O Dyna-Q+ descende diretamente do **Q-learning** (Sutton & Barto, 2018, § 6.5) e de sua extensão *model-based*, o **Dyna-Q** (Sutton & Barto, 2018, § 8.2). Ele também herda dois conceitos centrais da Aula 02: o uso de passo constante $\alpha$ para lidar com ambientes não-estacionários (§ 06 da Aula 02) e a adição de um bônus de incerteza para dirigir a exploração, como no UCB (§ 08 da Aula 02).

No **Q-learning** (aprendizado direto) e na fase de planejamento do **Dyna-Q**, a atualização da função ação-valor segue o mesmo esqueleto incremental visto na Aula 02 — $\text{NewEstimate} \leftarrow \text{OldEstimate} + \text{StepSize}[\text{Target} - \text{OldEstimate}]$ — com o alvo dado pela recompensa registrada mais o valor máximo descontado do próximo estado:

$$Q(S, A) \leftarrow Q(S, A) + \alpha \left[ R + \gamma \max_{a} Q(S', a) - Q(S, A) \right]$$

No **Dyna-Q+**, a atualização com experiência real permanece idêntica à do Q-learning acima, mas a atualização na **fase de planejamento** altera o termo de recompensa no alvo, acrescentando o bônus de exploração $\kappa\sqrt{\tau(S, A)}$:

$$Q(S, A) \leftarrow Q(S, A) + \alpha \left[ \left( R + \kappa \sqrt{\tau(S, A)} \right) + \gamma \max_{a} Q(S', a) - Q(S, A) \right]$$

A diferença exata está localizada **exclusivamente no alvo do planejamento**: o par $(S, A)$ simulado recebe uma recompensa artificialmente inflada pelo tempo $\tau(S, A)$ decorrido desde a última vez em que foi testado na realidade. A recompensa real $R_{t+1}$ e o modelo armazenado nunca são contaminados pelo bônus.

### 3. Tabela de símbolos

O texto e o código seguem integralmente a notação do glossário da disciplina (baseada em Sutton & Barto, 2018). A tabela abaixo consolida os símbolos do curso, os termos introduzidos pelo Dyna-Q+ e a tradução em relação à notação adotada por Lapan (2024) para evitar ambiguidades.

| Conceito | Notação da disciplina (S&B 2018) | Notação em Lapan (2024) | Papel no Dyna-Q+ |
|---|---|---|---|
| Estado no instante $t$ | $S_t$ (ou $s \in \mathcal{S}$) | $s_t$ | Posição do agente no labirinto |
| Ação escolhida em $t$ | $A_t$ (ou $a \in \mathcal{A}$) | $a_t$ | Direção de movimento (cima, baixo, esquerda, direita) |
| Recompensa após $A_t$ em $S_t$ | $R_{t+1}$ | $r_t$ | Recompensa real devolvida pelo ambiente ($1$ no objetivo, $0$ caso contrário) |
| Retorno a partir de $t$ | $G_t$ | $R_t$ | Soma descontada de recompensas futuras |
| Política | $\pi(a \mid s)$ | $\pi(a \mid s)$ | Regra $\varepsilon$-gulosa derivada de $Q(s, a)$ |
| Função valor de ação real | $q_\pi(s, a)$ / $q_*(s, a)$ | $Q^\pi(s, a)$ / $Q^*(s, a)$ | Valor verdadeiro da ação $a$ no estado $s$ |
| Estimativa tabular de $q_*$ | $Q(s, a)$ | $Q(s, a)$ | Tabela atualizada por experiência real e planejamento |
| Fator de desconto | $\gamma \in [0, 1)$ | $\gamma$ | Peso dado às recompensas futuras |
| Taxa de aprendizado | $\alpha \in (0, 1]$ | $\alpha$ | Passo constante da atualização temporal |
| Passos de planejamento | $n$ | — | Número de atualizações simuladas por passo real |
| Modelo aprendido | $\text{Model}(s, a)$ | — | Registro tabular de $(R, S')$ para o par $(s, a)$ |
| Tempo de ausência | $\tau(s, a)$ | — | Passos reais desde a última execução de $(s, a)$ |
| Peso do bônus | $\kappa \ge 0$ | — | Escala do bônus de exploração no planejamento |

### 4. Hipóteses

* **Propriedade de Markov:** assume-se que a transição $(S_t, A_t) \mapsto (R_{t+1}, S_{t+1})$ depende apenas do estado e da ação atuais. Se o ambiente for parcialmente observável, o modelo tabular pode sobrescrever transições incompatíveis no mesmo estado.
* **Ambiente determinístico (na versão tabular clássica):** o modelo armazena apenas a *última* tupla $(R, S')$ observada para cada par $(s, a)$ (Sutton & Barto, 2018, § 8.2). Se as transições forem estocásticas, a tabela oscila entre desfechos aleatórios e o planejamento propaga estimativas enviesadas.
* **Desconto $\gamma < 1$:** garante contração do operador de Bellman e evita que o valor acumulado de laços ou recompensas artificiais no planejamento cresça sem limite.
* **Mudanças lentas ou pontuais:** assume-se que o ambiente permanece estável por intervalos longos o bastante para o agente explorar o novo caminho e amortizar o custo de exploração. Se o labirinto mudar a cada poucos passos, o modelo nunca se torna útil antes de ficar obsoleto.
* **Escala adequada de $\kappa$:** assume-se que $\kappa\sqrt{\tau}$ é pequeno o bastante para não superar permanentemente a recompensa real do objetivo, mas grande o bastante para atrair o agente a testar transições antigas. Quando $\kappa$ é grande demais, o agente abandona o caminho ótimo para ficar "passeando" em estados antigos atrás do bônus.

---

## A ideia

Imagine que você dirige todos os dias de casa para o trabalho por uma avenida conhecida. Na sua cabeça, existe um mapa mental (o **modelo**) que diz quais ruas estão abertas e quanto tempo cada trajeto leva. Um dia, a prefeitura inaugura um viaduto que corta o caminho pela metade — mas a sua avenida antiga continua funcionando perfeitamente.

Se você sempre confiar no seu mapa mental e escolher a rota que nele parece a melhor, nunca vai passar perto do viaduto novo e nunca vai descobrir que o mapa ficou desatualizado. O **Dyna-Q** sofre exatamente disso: como o planejamento reforça o que já está no modelo, o agente fica cada vez mais convicto da rota antiga.

O **Dyna-Q+** introduz uma desconfiança sistemática sobre o próprio mapa. Para cada par estado-ação, o agente anota há quanto tempo não testa aquela transição no mundo real. Enquanto revisa mentalmente suas rotas (o planejamento), ele passa a adicionar um pequeno prêmio imaginário às transições que não visita há muito tempo. Quanto mais tempo passa sem conferir uma rua, mais atraente ela se torna no planejamento.

Em algum momento, esse prêmio imaginário se acumula o suficiente para que o agente resolva desviar do trajeto habitual e verificar a região esquecida na prática. Se nada mudou, o relógio daquela transição zera, o bônus desaparece e o agente volta à rota normal. Se um atalho foi aberto, o agente descobre a nova transição real, atualiza o modelo e o planejamento se encarrega de espalhar a novidade rapidamente pelo resto do mapa.

O diagrama abaixo resume o fluxo de dados da arquitetura Dyna-Q+, destacando o ponto exato onde o bônus $\kappa\sqrt{\tau}$ atua:

```mermaid
flowchart LR
    ENV["Ambiente<br/>(pode mudar em t)"] -->|"(S_t, R_{t+1}, S_{t+1})"| REAL["1. Aprendizado Direto<br/>Q-learning (sem bônus)"]
    ENV -->|"(S_t, A_t, R_{t+1}, S_{t+1})"| MOD["2. Modelo Tabular + Relógio<br/>Model(S,A) e UltimoAcesso(S,A) = t"]
    MOD -->|"n amostras simuladas<br/>(S_sim, A_sim, R_sim, S'_sim)"| PLAN["3. Planejamento Dyna-Q+<br/>R_plan = R_sim + κ √τ<br/>(bônus entra SÓ aqui)"]
    REAL -->|"atualiza Q(S_t, A_t)"| QTAB["Tabela Q(s, a)"]
    PLAN -->|"atualiza Q(S_sim, A_sim)"| QTAB
    QTAB -->|"política ε-gulosa"| POL["Escolha de A_t"]
    POL -->|"A_t"| ENV
```

---

## Formalização

Em um MDP tabular com conjunto finito de estados $\mathcal{S}$ e ações $\mathcal{A}$, o agente interage com o ambiente em passos discretos $t = 1, 2, \dots$. No instante $t$, encontrando-se no estado $S_t$, ele seleciona uma ação $A_t$ segundo a política $\varepsilon$-gulosa sobre a tabela atual $Q(S_t, \cdot)$, recebe a recompensa real $R_{t+1}$ e transita para $S_{t+1}$.

A partir dessa transição real, o agente executa primeiro a atualização direta do Q-learning (Sutton & Barto, 2018, § 6.5), cuja regra é:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_{a \in \mathcal{A}} Q(S_{t+1}, a) - Q(S_t, A_t) \right]$$

Quando $S_{t+1}$ é um estado terminal, o valor futuro é nulo ($\max_a Q(S_{t+1}, a) = 0$) e o alvo reduz-se a $R_{t+1}$.

Em seguida, o agente atualiza seu modelo determinístico registrando a transição observada e grava o instante $t$ como o último acesso real daquele par estado-ação. Definimos $\text{UltimoAcesso}(s, a)$ como o passo global da última execução real de $(s, a)$, inicializado em $0$. Assim, o tempo decorrido desde a última visita real é dado por:

$$\tau(s, a) = t - \text{UltimoAcesso}(s, a)$$

Na etapa de planejamento, o agente realiza $n$ atualizações simuladas. Em cada iteração, sorteia uniformemente um estado $S$ já visitado e uma ação $A$ disponível no modelo para aquele estado, consulta a transição armazenada $(R, S') \leftarrow \text{Model}(S, A)$ e forma uma recompensa efetiva de planejamento acrescida do bônus de exploração (Sutton & Barto, 2018, § 8.3):

$$R_{\text{plan}} = R + \kappa \sqrt{\tau(S, A)}$$

O uso da função $\sqrt{\tau}$ (em vez de um crescimento linear em $\tau$) faz com que o incentivo cresça de forma moderada e côncava, evitando que o bônus domine rapidamente a escala de recompensas reais do ambiente — um comportamento análogo ao papel da raiz quadrada no termo de exploração do UCB visto na Aula 02.

Com $R_{\text{plan}}$ definido, a atualização simulada de $Q(S, A)$ segue a regra do Q-learning sobre o modelo:

$$Q(S, A) \leftarrow Q(S, A) + \alpha \left[ R + \kappa \sqrt{\tau(S, A)} + \gamma \max_{a \in \mathcal{A}} Q(S', a) - Q(S, A) \right]$$

Há um detalhe formal essencial destacado por Sutton & Barto (2018, § 8.3, nota de rodapé): para que o agente consiga testar ações que **nunca** foram escolhidas em um estado já visitado $s$, essas ações também precisam entrar no modelo na primeira vez em que $s$ é visitado, modeladas como uma transição que devolve recompensa $0$ e mantém o agente no próprio estado $s$:

$$\text{Model}(s, a) \leftarrow (0, s) \quad \text{para toda } a \in \mathcal{A} \text{ ainda não executada em } s$$

Sem essa inicialização, uma ação que nunca foi tentada em um estado da fronteira do obstáculo jamais seria sorteada no planejamento, e o bônus $\kappa\sqrt{\tau}$ nunca teria oportunidade de empurrar o agente para testá-la. Mais uma vez, **o núcleo do Dyna-Q+ consiste em envelhecer o modelo por meio de $\kappa\sqrt{\tau}$ apenas no planejamento**, preservando a fidelidade das transições reais e mantendo o agente sensível a mudanças no ambiente.

---

## Pseudocódigo

O algoritmo abaixo segue o estilo de caixa do livro-texto (Sutton & Barto, 2018, § 8.2–8.3) e corresponde linha por linha à implementação em `scripts/dyna_q_plus.py`.

```text
INICIALIZE:
    Q(s, a) ← 0,  UltimoAcesso(s, a) ← 0   para todo s ∈ S, a ∈ A
    Model ← vazio
    Visitados ← conjunto vazio
    t ← 0

REPITA, para cada passo de interação até T:
    t ← t + 1
    SE início de episódio ENTÃO
        S ← estado inicial
    FIMSE

    A ← seleção ε-gulosa a partir de Q(S, ·)
    Execute A no ambiente; observe R_{t+1}, S' e indicador terminal

    // 1. Aprendizado direto (Q-learning, sem bônus)
    SE S' é terminal ENTÃO
        Alvo ← R_{t+1}
    SENÃO
        Alvo ← R_{t+1} + γ max_a Q(S', a)
    FIMSE
    Q(S, A) ← Q(S, A) + α [ Alvo − Q(S, A) ]

    // 2. Atualização do modelo tabular
    SE S ∉ Visitados ENTÃO
        Adicione S a Visitados
        Para todo a ∈ A:  Model(S, a) ← (0, S, falso)   // ações ainda não tentadas
    FIMSE
    Model(S, A) ← (R_{t+1}, S', terminal)
    UltimoAcesso(S, A) ← t

    // 3. Planejamento (n atualizações simuladas com bônus)
    REPITA n vezes:
        S_sim ← estado sorteado uniformemente de Visitados
        A_sim ← ação sorteada uniformemente de A
        (R_sim, S'_sim, term_sim) ← Model(S_sim, A_sim)
        τ ← t − UltimoAcesso(S_sim, A_sim)
        R_plan ← R_sim + κ √τ
        SE term_sim ENTÃO
            Alvo_sim ← R_plan
        SENÃO
            Alvo_sim ← R_plan + γ max_a Q(S'_sim, a)
        FIMSE
        Q(S_sim, A_sim) ← Q(S_sim, A_sim) + α [ Alvo_sim − Q(S_sim, A_sim) ]
    FIMREPITA

    SE terminal ENTÃO
        S ← estado inicial
    SENÃO
        S ← S'
    FIMSE
FIMREPITA
```

---

## Implementação

Traduzir o pseudocódigo acima para um código limpo em `scripts/dyna_q_plus.py` exige explicitar decisões que o livro deixa implícitas:

* **Representação do modelo e de $\tau$:** em vez de incrementar uma matriz inteira de contadores $\tau(s, a)$ a cada passo $t$ (custo $O(|\mathcal{S}||\mathcal{A}|)$ por passo), armazenamos apenas o instante `ultimo_acesso[s, a] = t` no momento da visita real e calculamos `tau = t - ultimo_acesso[s_sim, a_sim]` sob demanda durante o planejamento, em tempo $O(1)$.
* **Separação entre Dyna-Q e Dyna-Q+:** no Dyna-Q padrão ($\kappa = 0$), apenas ações efetivamente executadas em $s$ entram em `modelo[s]`. No Dyna-Q+ ($\kappa > 0$), todas as quatro ações entram em `modelo[s]` na primeira visita a $s$ com transição `(0.0, s, False)`, exatamente como especificado na nota de rodapé de Sutton & Barto (2018, § 8.3).
* **Desempate aleatório no `argmax`:** assim como nos scripts da Aula 02, `escolha_gulosa` sorteia uniformemente entre as ações empatadas no valor máximo. Sem isso, enquanto $Q(s, a) = 0$ no início do labirinto, o agente ficaria preso tentando sempre a ação `0` (cima) contra a parede.
* **Máscara de estado terminal (`1 - terminou`):** tanto na atualização real quanto na simulada, o termo de *bootstrapping* é multiplicado por `1.0 - float(terminou)`. Esquecer essa máscara faz o agente propagar o valor do estado inicial de volta para o objetivo, distorcendo toda a função $Q$.
* **Sensibilidade aos hiperparâmetros:** o livro usa $\alpha = 1{,}0$ nos labirintos determinísticos da § 8.3 (onde a última transição observada é exata), $\gamma = 0{,}95$, $\varepsilon = 0{,}1$ e $n = 50$ passos de planejamento. O parâmetro crítico é $\kappa$: se $\kappa$ for pequeno demais (ex.: $10^{-5}$), o bônus não vence a diferença de valor do caminho atual dentro do horizonte; se for alto demais (ex.: $10^{-1}$), o bônus supera o ganho do objetivo e o agente passa a vagar pelo labirinto.

---

## Experimento: o bônus $\kappa\sqrt{\tau}$ recupera o agente quando o ambiente muda?

Para testar a formalização, reproduzimos os dois cenários clássicos de Sutton & Barto (2018, § 8.3) em uma grade $6 \times 9$ com recompensa $1$ ao atingir o objetivo $(0, 8)$ e $0$ nos demais passos, comparando **Q-learning** ($n = 0$, linha de base *model-free*), **Dyna-Q** ($n = 50, \kappa = 0$, linha de base *model-based* sem bônus) e **Dyna-Q+** ($n = 50, \kappa = 10^{-3}$). Todos os experimentos foram executados com **20 sementes** independentes, reportando média e faixa de desvio padrão ($\pm 1\sigma$).

## Experimento: o bônus $\kappa\sqrt{\tau}$ recupera o agente quando o ambiente muda?

Para testar a formalização, reproduzimos os dois cenários clássicos de Sutton & Barto (2018, § 8.3) em uma grade $6 \times 9$ com recompensa $1$ ao atingir o objetivo $(0, 8)$ e $0$ nos demais passos, comparando **Q-learning** ($n = 0$, linha de base *model-free*), **Dyna-Q** ($n = 50, \kappa = 0$, linha de base *model-based* sem bônus) e **Dyna-Q+** ($n = 50, \kappa = 10^{-3}$). Todos os experimentos foram executados com **20 sementes** independentes, reportando média e faixa de desvio padrão ($\pm 1\sigma$).

### 1. Labirinto com bloqueio (*Blocking Maze*, Fig. 8.4)

Nos primeiros 1000 passos, a única passagem para o objetivo está na coluna da direita; em $t = 1000$, essa passagem é fechada e uma nova se abre à esquerda.

![Comparação no labirinto com bloqueio](media/dyna_bloqueio.png)

* **O que a figura mostra:** antes da mudança ($t \le 1000$), Dyna-Q ($43{,}7 \pm 27{,}3$) e Dyna-Q+ ($70{,}6 \pm 5{,}7$) acumulam recompensa muito mais rápido que o Q-learning puro ($2{,}8 \pm 1{,}9$). Em $t = 1000$, ambas as curvas *model-based* achatam temporariamente quando o caminho antigo é bloqueado. O Dyna-Q+ retoma a inclinação positiva de forma consistente em todas as sementes, atingindo **$162{,}9 \pm 5{,}0$** de recompensa acumulada final (ganho de $92{,}3 \pm 2{,}3$ após o bloqueio), contra **$72{,}5 \pm 36{,}1$** do Dyna-Q (ganho de $28{,}8 \pm 39{,}6$) e **$6{,}0 \pm 2{,}1$** do Q-learning.
* **Por que era esse o resultado esperado:** embora o bloqueio force eventualmente o Dyna-Q a revisar o modelo ao colidir com a parede nova, a alta variabilidade do Dyna-Q ($\pm 39{,}6$ no ganho pós-mudança) mostra que várias sementes demoram a descobrir a nova passagem à esquerda apenas com exploração $\varepsilon$-gulosa. No Dyna-Q+, o bônus $\kappa\sqrt{\tau}$ somado à inclusão de ações não tentadas no modelo reduz drasticamente a variância entre sementes e acelera tanto a exploração inicial quanto a recuperação após $t = 1000$.

### 2. Labirinto com atalho (*Shortcut Maze*, Fig. 8.5)

Nos primeiros 3000 passos, apenas o caminho longo pela esquerda está aberto; em $t = 3000$, abre-se um atalho curto pela direita, mas o caminho antigo continua funcionando normalmente.

![Comparação no labirinto com atalho](media/dyna_atalho.png)

* **O que a figura mostra:** até $t = 3000$, Dyna-Q ($118{,}6 \pm 29{,}9$) e Dyna-Q+ ($136{,}8 \pm 3{,}8$) operam sob o mesmo caminho longo (com variância bem menor no Dyna-Q+). Após $t = 3000$, a inclinação da curva do Dyna-Q praticamente não muda: ele ganha apenas **$165{,}2 \pm 2{,}4$** nos 3000 passos finais, encerrando em **$283{,}9 \pm 29{,}6$**. Já a curva do Dyna-Q+ dobra claramente para cima pouco depois da mudança, ganhando **$227{,}3 \pm 6{,}2$** após $t = 3000$ (um aumento de ~38% na taxa de recompensa) e encerrando em **$364{,}1 \pm 8{,}8$** (contra $116{,}2 \pm 60{,}8$ do Q-learning).
* **Por que era esse o resultado esperado:** este é o experimento que prova o ponto central. Como o ambiente melhorou sem quebrar a política atual, o Dyna-Q não tem motivo para duvidar do seu modelo e permanece no caminho longo. No Dyna-Q+, o crescimento de $\kappa\sqrt{\tau}$ sobre as ações voltadas para a parede direita torna aquela região temporariamente mais atraente no planejamento, induzindo o agente a testar a antiga parede, descobrir a passagem livre e adotar o atalho.

A animação abaixo ilustra esse mecanismo em uma execução individual (gerada por `scripts/dyna_animacao.py`): enquanto o mapa de calor de $\max_a Q(s, a)$ e as setas da política do **Dyna-Q** permanecem presos à esquerda após $t = 3000$, o **Dyna-Q+** redireciona as setas para o atalho à direita, coincidindo com a mudança de inclinação na curva de recompensa acumulada.

![Evolução da política no labirinto com atalho](media/dyna_atalho.gif)

### 3. Varredura de $\kappa$ no labirinto com atalho

Para medir o custo do bônus de exploração, varremos $\kappa \in \{0, 10^{-5}, 10^{-4}, 10^{-3}, 5\cdot 10^{-3}, 10^{-2}, 5\cdot 10^{-2}, 10^{-1}\}$ no *Shortcut Maze* com 20 sementes.

![Varredura de kappa no labirinto com atalho](media/dyna_varredura.png)

* **O que a figura mostra:** a curva exibe o formato em **U invertido** com uma queda abrupta para valores altos de $\kappa$. Na linha de base ($\kappa = 0$, Dyna-Q), o retorno é $283{,}9 \pm 29{,}6$. Para $\kappa = 10^{-5}$ e $\kappa = 10^{-4}$, o desempenho sobe para um patamar intermediário ($318{,}4 \pm 7{,}7$) devido à exploração inicial mais estável (ações não tentadas no modelo), mas sem força suficiente para descobrir o atalho. O pico ocorre em **$\kappa = 10^{-3}$**, atingindo **$364{,}1 \pm 8{,}8$**. A partir de $\kappa = 5\cdot 10^{-3}$, o desempenho colapsa para **$7{,}0 \pm 2{,}2$** (mantendo-se entre $6{,}5$ e $6{,}7$ até $\kappa = 10^{-1}$).
* **Por que era esse o resultado esperado:** o bônus $\kappa\sqrt{\tau}$ governa o equilíbrio entre recompensa real e curiosidade artificial. Quando $\kappa$ é pequeno demais ($\le 10^{-4}$), o bônus não supera a diferença de valor do caminho atual dentro do horizonte de 6000 passos. Quando $\kappa$ cresce demais ($\ge 5\cdot 10^{-3}$), o retorno descontado acumulado de vagar coletando bônus no planejamento — da ordem de $\frac{\kappa\sqrt{\tau}}{1 - \gamma} = 20\,\kappa\sqrt{\tau}$ para $\gamma = 0{,}95$ — rapidamente ultrapassa a recompensa real do objetivo ($1{,}0$), levando o agente a abandonar o alvo para revisitar indefinidamente células antigas do labirinto.
* **Por que era esse o resultado esperado:** este é o experimento que prova o ponto central. Como o ambiente melhorou sem quebrar a política atual, o Dyna-Q não tem motivo para duvidar do seu modelo. No Dyna-Q+, o crescimento de $\kappa\sqrt{\tau}$ sobre as ações voltadas para a parede direita torna aquela região temporariamente mais atraente no planejamento, induzindo o agente a testar a antiga parede, descobrir a passagem livre e adotar o atalho.

A animação abaixo ilustra esse mecanismo em uma execução individual (gerada por `scripts/dyna_animacao.py`): enquanto o mapa de calor de $\max_a Q(s, a)$ e as setas da política do **Dyna-Q** permanecem presos à esquerda após $t = 3000$, o **Dyna-Q+** redireciona as setas para o atalho à direita, coincidindo com a mudança de inclinação na curva de recompensa acumulada.

![Evolução da política no labirinto com atalho](media/dyna_atalho.gif)

### 3. Varredura de $\kappa$ no labirinto com atalho

Para medir o custo do bônus de exploração, varremos $\kappa \in \{0, 10^{-5}, 10^{-4}, 10^{-3}, 5\cdot 10^{-3}, 10^{-2}, 5\cdot 10^{-2}, 10^{-1}\}$ no *Shortcut Maze* com 20 sementes.

![Varredura de kappa no labirinto com atalho](media/dyna_varredura.png)

* **O que a figura mostra:** a curva exibe o formato clássico em **U invertido** (como no estudo de parâmetros da Aula 02). Para $\kappa = 0$ e $\kappa = 10^{-5}$, o desempenho fica estagnado no patamar do Dyna-Q (`[PREENCHER]`). O pico ocorre em $\kappa = $ `[PREENCHER]`, com `[PREENCHER]` de recompensa acumulada. Para valores altos ($\kappa \ge 5\cdot 10^{-2}$), o desempenho cai drasticamente (`[PREENCHER]`).
* **Por que era esse o resultado esperado:** o bônus $\kappa\sqrt{\tau}$ governa diretamente o dilema exploração × explotação sobre o modelo. Pequeno demais, nunca supera a diferença entre o caminho antigo e o desconhecido; grande demais, faz o bônus artificial superar o valor descontado da recompensa real do objetivo, levando o agente a abandonar o atalho para revisitar cantos irrelevantes do labirinto.

---

## Limites

Apesar de resolver com elegância a obsolescência do modelo em grades determinísticas, o Dyna-Q+ falha em cenários mais gerais:

* **Ambientes estocásticos:** como o modelo tabular guarda apenas a última transição observada $(R, S')$, qualquer aleatoriedade nas transições ou recompensas faz o modelo sobrescrever eventos prováveis com eventos raros. A solução exige modelos probabilísticos (estimando $\hat{p}(s', r \mid s, a)$) ou modelos gerativos aprendidos.
* **Ineficiência do planejamento uniforme:** sortear $(S, A)$ uniformemente entre todos os estados visitados desperdiça boa parte das $n$ atualizações em regiões onde o valor $Q$ já convergiu. O método seguinte no livro — ***Prioritized Sweeping*** (Sutton & Barto, 2018, § 8.4) — resolve isso mantendo uma fila de prioridade ordenada pela magnitude do erro TD, focando o planejamento onde o modelo acabou de mudar.
* **Espaços de estados grandes ou contínuos:** manter tabelas explícitas para $Q(s, a)$, $\text{Model}(s, a)$ e $\text{UltimoAcesso}(s, a)$ não escala quando $|\mathcal{S}|$ é grande ou contínuo. Em RL com aproximação de funções (capítulos 9–11 de Sutton & Barto, 2018; Lapan, 2024), o planejamento passa a depender de modelos neurais aproximados e enfrenta erros compostos de previsão (*model bias*).
* **Sensibilidade à escala de recompensas:** como $\kappa$ se soma diretamente a $R$, um valor adequado de $\kappa$ depende da magnitude das recompensas do problema e do horizonte $T$ (assim como o parâmetro $c$ do UCB na Aula 02).

---

## Referências

* **SUTTON, R. S.; BARTO, A. G.** *Reinforcement Learning: An Introduction*. 2. ed. Cambridge: MIT Press, 2018.
  * **§ 2.5 e § 2.7:** passo constante $\alpha$ em problemas não-estacionários e seleção UCB (base conceitual herdada da Aula 02).
  * **§ 6.5:** Q-learning tabular (*off-policy* TD control), que forma a atualização direta do Dyna-Q+.
  * **§ 8.1–8.2:** arquitetura Dyna, integração entre aprendizado direto e planejamento, e algoritmo Dyna-Q.
  * **§ 8.3:** modelos incorretos, labirinto com bloqueio (Fig. 8.4), labirinto com atalho (Fig. 8.5), formulação do Dyna-Q+ com bônus $\kappa\sqrt{\tau}$ e nota de rodapé sobre ações ainda não tentadas.
  * **§ 8.4:** *Prioritized Sweeping*, discutido na seção de Limites como evolução direta do planejamento uniforme.
* **LAPAN, M.** *Deep Reinforcement Learning Hands-on*. 3. ed. Birmingham: Packt Publishing, 2024.
  * **Cap. 1 e Cap. 5:** notação alternativa para recompensas ($r_t$ em vez de $R_{t+1}$) e funções valor ($Q^*(s, a)$), mapeada na Tabela de Símbolos.
* **Notas da disciplina (PPGI071 — UFAL):** Aulas 01 e 02 (*Introdução* e *Multi-armed bandits*), utilizadas como referência para a notação, o esqueleto de atualização incremental e o padrão de CLI dos scripts.

### Divergências entre fontes

1. **Índice temporal da recompensa:** Lapan (2024) e diversas implementações online denotam a recompensa resultante de $(S_t, A_t)$ por $r_t$; neste material seguimos estritamente Sutton & Barto (2018) e o glossário da disciplina, usando $R_{t+1}$.
2. **Ações nunca tentadas em estados visitados:** muitas implementações didáticas do Dyna-Q+ encontradas na internet sorteiam apenas pares $(s, a)$ já executados na realidade, omitindo a nota de rodapé de Sutton & Barto (2018, § 8.3). Aqui seguimos a versão fiel ao livro, inicializando ações não tentadas de estados visitados como $(0, s)$, o que é decisivo para que o agente descubra o atalho quando a ação voltada para a parede antiga nunca foi testada.

---

*Declaração de uso de IA generativa:* foi utilizada IA generativa (Gemini) como apoio para estruturar o texto didático, revisar a aderência à notação do curso e depurar a implementação dos scripts experimentais; toda a formalização, o código e os resultados foram conferidos diretamente contra Sutton & Barto (2018, § 8.2–8.3).