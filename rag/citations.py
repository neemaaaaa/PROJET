"""Citations : ce que le modèle a réellement cité, et ce qui ne peut pas l'être.

Retrouvé ≠ cité. On récupère 5 passages, le modèle en utilise souvent 1 ou 2 :
l'interface ne doit afficher comme « sources » que les passages cités, et signaler
les numéros qui ne correspondent à aucun passage (ex. [7] alors qu'il n'y en a que 5).
"""
import re

# V2 impose une phrase exacte (generation.ABSTAIN) ; les autres formules couvrent les refus « libres »
# de V1. Moralité : un refus en texte libre est difficile à détecter, d'où la phrase imposée.
ABSTENTION = re.compile(r"absente? du corpus|ne dispose pas de cette information|aucune (information|mention)|"
                        r"ne figure pas|je ne (peux|trouve) pas|pas (d'information|trouvé|mentionné)|"
                        r"pas présente? dans les extraits|ne contiennent aucun",
                        re.IGNORECASE)


def cited_numbers(answer):
    r"""Tous les numéros cités, triés, sans doublon.

        "Oui [1]. Voir aussi [2, 4] et [2][3]."  → [1, 2, 3, 4]
        "Pas de citation"                         → []
        None                                      → []

    Pseudo-code :
        1. trouver tous les groupes entre crochets qui ne contiennent que chiffres, virgules, espaces
           regex : r"\[([\d,\s]+)\]"   (re.findall renvoie le contenu du groupe)
        2. dans chaque groupe, extraire les nombres : re.findall(r"\d+", groupe)
        3. renvoyer sorted(set(...)) en int

    Attention : un des tests vient d'un vrai bug vu avec gpt-oss-120b. Lisez-le.
    """
    groups = re.findall(r"\[([\d,\s]+)\]", (answer or "").replace("【", "[").replace("】", "]"))
    return sorted({int(n) for group in groups for n in re.findall(r"\d+", group)})


def check_citations(answer, n_passages):
    """Sépare les citations valides (1..n_passages) des invalides.

        check_citations("Voir [1] et [7].", 5)  → ([1], [7])

    Renvoie un tuple (valides, invalides), deux listes triées.
    """
    valid, invalid = [], []
    for n in cited_numbers(answer):
        (valid if 1 <= n <= n_passages else invalid).append(n)
    return valid, invalid


def is_abstention(answer):
    """Le modèle dit-il que l'information est absente ? (heuristique simple, à vérifier en éval)"""
    return bool(ABSTENTION.search((answer or "").replace("【", "[").replace("】", "]")))
