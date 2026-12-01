# Prototype & benchmark — `solve_min_edge_fix` amélioré

Évaluation locale sur PC (`Python 3.13.17`, `scipy 1.18.1` / HiGHS, `networkx 3.7`, `ortools` absent) de l'amélioration exacte de `villa/spiral-fitting/find_inconsistent_windings.py::solve_min_edge_fix` issue de l'audit Antinuous `f6245a02`.

## Fichiers
- `bench_winding_repair.py` : implémente la formulation exacte `villa` (`M = 2*big + max|D| + 1`), la version améliorée drop-in (`solve_min_edge_fix_improved`), le vérificateur indépendant `fractions.Fraction`, le contre-exemple minimal 7 nœuds / 14 arêtes contre la coupe minimale, et le benchmark synthétique + réel PHercParis4.
- `results_winding.json` : sortie brute horodatée de toutes les mesures et vérifications.

## Méthode du solveur amélioré (`solve_min_edge_fix_improved`)
1. Contraction des arêtes non éditables et résolution des boucles (`u == v`).
2. Décomposition itérative en composantes biconnectées de Tarjan (élimine tous les ponts).
3. Élagage des composantes déjà cohérentes (holonomie nulle) et recentrage par potentiel d'arbre couvrant + réduction série (sommets de degré 2).
4. Warm-start exact entier via LP L1 totalement unimodulaire + descente ICM (`UB`), recentrage `d'_e = 0` sur les arêtes satisfaites, borne big-M par composante `M_B = sum|d'_e|`.
5. Packing glouton de cycles inconsistants arêtes-disjoints (`LB_pack`), coupes LP de cycles courts par Dijkstra à 2 étiquettes, puis MILP binaire pur par couverture de cycles + séparation paresseuse BFS (avec repli big-M serré `M_B`).

## Résultats mesurés (plafond 10 s / run)
- **Contre-exemple 7 nœuds / 14 arêtes** : reproduit (`villa` = `improved` = 2 liens authentiques coupés, recall `0.0` sur les 3 sauts corrélés ; objectif group-sparse = 1 groupe, recall `1.0`, tous vérifiés `Fraction` PASS).
- **Synthétique cylindrique (1k & 5k arêtes ; 0,5 %, 2 %, 5 % ; 3 seeds = 18 cas)** :
  - `improved` : **18/18 optimal** (`0,0125 s` à `4,4764 s`), **18/18 vérifiés `Fraction` PASS**.
  - `villa` : **4/18 optimal** (`1k@0,5%` 3/3 en `0,186–0,396 s`, `1k@2% s=1` en `4,147 s`), **14/18 timeout** (`> 10 s`).
  - Parité exacte `improved == villa` sur les 4 cas où `villa` termine : **4/4**.
- **Graphe réel PHercParis4 (12 839 nœuds, 26 943 arêtes)** :
  - Sources locales : `2026-11-29-prix-20k-fits/out/s1/extracted/human/` + `2026-11-29-antinuous/essai-local/out-avant/attachments.json` + `2026-11-27-fit-h100/inputs-small/umbilicus.json`.
  - `villa` : **timeout** (presolve > 15 s, `big_M = 22 898`).
  - `improved` : **optimal `obj = 13` en `2,3068 s`** (5 178 ponts élagués, 5/91 BCCs incohérentes, `M_B <= 9`), vérifié `Fraction` **PASS** (`0` violation, `0` coupe redondante).
