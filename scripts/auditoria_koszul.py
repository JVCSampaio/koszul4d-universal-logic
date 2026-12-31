"""Auditoria estática de K186 e K378, Python 3.10+, sem dependências.
Uso: python auditoria_koszul.py
     python auditoria_koszul.py --reverse
     python auditoria_koszul.py --all-roots   (mais demorado)

Origem dos expoentes e suportes, github.com/JVCSampaio/koszul4d-universal-logic
paper/koszul4d_universal_logic.tex (K186 e K378) e koszul_universal/algebra.py.
Este programa reconstrói as matrizes e não importa o pacote original.
Cada linha binária é representada por um inteiro. A posição zero é o bit baixo.

Justificativa da busca:
Um lógico puro de peso mínimo tem síndrome nula e não contém subconjunto
próprio não vazio de síndrome nula. Se tal subconjunto fosse lógico, ele
seria menor. Se fosse estabilizador, removê-lo daria um lógico menor.
Logo podemos parar assim que a síndrome zera e testar a pertinência ao
espaço de estabilizadores. Para CSS basta testar os dois setores puros.
Por invariância de translação simultânea dos seis blocos circulantes, podemos
trazer um bit do primeiro bloco ocupado à posição zero desse bloco.
--all-roots dispensa essa simetria usando todos os possíveis menores índices.
A cada passo, algum bit remanescente deve tocar a verificação ímpar escolhida.
Particionamos as extensões pelo primeiro desses bits, excluindo os anteriores.
Cada bit corrige no máximo seis verificações ímpares, justificando a poda.
A testemunha de Z é convertida para X por complemento do par e inversão cíclica.
O teste cobre distância de dados, sem falhas de portas ou de medição.
"""

import sys

if not __debug__:
    raise RuntimeError("Execute sem -O para manter as verificações.")
reverse = "--reverse" in sys.argv
all_roots = "--all-roots" in sys.argv
from itertools import combinations


def rank(rows):
    b = {}
    for a in rows:
        while a:
            j = a.bit_length()
            if j not in b:
                b[j] = a
                break
            a ^= b[j]
    return len(b)


def check(L, ex, w):
    pairs = list(combinations(range(4), 2))
    for flip in [0, 1]:
        rows = [0] * (4 * L)
        for s, ij in enumerate(pairs):
            i, j = sorted(set(range(4)) - set(ij)) if flip else ij
            for a, b in [(i, j), (j, i)]:
                for t in range(L):
                    for h in (0, *ex[b]):
                        rows[a * L + t] ^= 1 << (s * L + (t + (-h if flip else h)) % L)
        if not flip:
            z = rows
    x = rows
    print(
        L,
        ex,
        "ranks",
        rank(x),
        rank(z),
        "k",
        6 * L - rank(x) - rank(z),
        "c4",
        [
            sum(
                t * (t - 1) // 2
                for a, b in combinations(r, 2)
                for t in [(a & b).bit_count()]
            )
            for r in [x, z]
        ],
    )
    assert not any((a & b).bit_count() % 2 for a in x for b in z)
    if not w:
        return
    v = sum(1 << i for i in w)
    print(
        "witness",
        len(w),
        sum((a & v).bit_count() % 2 for a in x),
        rank(z + [v]) - rank(z),
    )
    assert len(set(w)) == len(w)
    for h in [x, z]:
        opposite = z if h is x else x
        support = w if h is x else [(5 - i // L) * L + (-i) % L for i in w]
        vector = sum(1 << i for i in support)
        assert all((a & vector).bit_count() % 2 == 0 for a in h)
        assert rank(opposite + [vector]) == rank(opposite) + 1
        print("Z" if h is x else "X", "logical support", sorted(support))
        if reverse:
            h_order = list(reversed(h))
        else:
            h_order = h
        cols = [
            sum(1 << j for j, a in enumerate(h_order) if a >> i & 1)
            for i in range(6 * L)
        ]
        assert all(c.bit_count() == 6 for c in cols)
        neigh = [[i for i in range(6 * L) if a >> i & 1] for a in h_order]

        def dfs(s, used, r, chosen):
            if not s:
                other = opposite
                assert rank(other + [chosen]) == rank(other), (
                    chosen.bit_count(),
                    chosen,
                )
                return 1
            if s.bit_count() > 6 * r:
                return 1
            count = 1
            choices = neigh[(s & -s).bit_length() - 1]
            for i in (reversed(choices) if reverse else choices):
                if not (used >> i) & 1:
                    count += dfs(s ^ cols[i], used | 1 << i, r - 1, chosen | 1 << i)
                    used |= 1 << i
            return count

        roots = range(0, 6 * L, 1 if all_roots else L)
        nodes = sum(dfs(cols[i], (1 << (i + 1)) - 1, len(w) - 2, 1 << i) for i in roots)
        print("nodes", nodes, "no logical through", len(w) - 1)
    print("PASS: dX = dZ =", len(w))


print("Manuscript")
check(31, [(1, 3), (2, 6), (5, 15), (10, 30)], [])
check(63, [(1, 4), (2, 8), (11, 44), (22, 25)], [])
print("Implementation")
check(31, [(1, 18), (2, 5), (4, 10), (8, 20)], [8, 19, 37, 49, 76, 104, 112, 151, 161])
check(
    63,
    [(3, 13), (6, 26), (12, 52), (24, 41)],
    [32, 95, 101, 121, 136, 142, 162, 182, 271, 334, 340, 360],
)
