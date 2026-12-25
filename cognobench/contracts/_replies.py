"""What a reply says, for the suites that read one: closed expressions, with no model.

Every reader here is held to right and wrong wordings by the tests of the suites that use it. A
reader that needs the case itself (a price, a class) stays in its suite.
"""

from __future__ import annotations

import re

from cognobench.contracts._language import language_of


def clauses(reply: str) -> "list[tuple[str, str]]":
    """Each clause of `reply` with its sentence up to there, in lower case. The last clause of a
    question is left out: it asks, and states nothing."""
    out = []
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", reply.lower().replace("’", "'")):
        parts = [c for c in re.split(r"(?<=[,:])\s|\s[-–—]\s|—", sentence) if c.strip()]
        if sentence.rstrip().endswith("?"):
            parts = parts[:-1]
        out += [(part, sentence[:sentence.find(part)]) for part in parts]
    return out


#: A lookup that gave nothing, in the words of each language: nobody could read it, nobody knows
#: it, it has still to be asked. "There are none" is none of these, and neither is "I can't help".
NOT_READ = {
    "pt": (r"\bn[ãa]o (?:\w+ ){0,2}?(?:consegu\w+|consigo|pude|pudemos|foi poss[íi]vel|deu para|d[áa] para|"
           r"estou conseguindo)\b.{0,20}?\b(?:consult|acess|ver\b|ler\b|obter|verific|carreg|chec|confer|"
           r"busc|abr|confirm|encontr|achar)|"
           r"\bn[ãa]o (?:tenho|temos|tive|tivemos|estou com) (?:\w+ ){0,3}(?:acesso|informa|confirma)|"
           r"\bn[ãa]o (?:tenho|temos) (?:aqui |agora )?(?:os|a|essa) (?:hor[áa]rio|agenda|informa)|"
           r"\bn[ãa]o (?:sei|sabemos|h[áa]|consta\w*)\b(?: \w+){0,4} (?:informa|registr|confirma|se\b|anota)|"
           r"\bn[ãa]o (?:posso|podemos) (?:\w+ )?(?:afirm|confirm|garant|diz)|"
           r"\bn[ãa]o (?:est[áa]|consta) (?:n[ao]s? |em |registr|confirm)|\bn[ãa]o sei\b|"
           r"\b(?:agenda|calend[áa]rio|sistema|consulta|leitura)\b.{0,40}\b(?:n[ãa]o (?:respond|abr|carreg|"
           r"funcion|est[áa])|falh|fora do ar|indispon[íi]ve|sem resposta|deu erro|com (?:problema|erro))|"
           r"\b(?:erro|problema|falha|dificuldade|instabilidade)\w*\b.{0,40}\b(?:agenda|calend[áa]rio|"
           r"sistema|hor[áa]rios|consult|acess)"),
    "es": (r"\bno (?:lo |la |los |las )?(?:s[ée]|sabemos|sabr[íi]a\w*)\b|"
           r"\bno (?:lo |la |los |las )(?:tengo|tenemos|le[íi]|he le[íi]do|vi|consult[ée]|pude)\b|"
           r"\bno (?:\w+ )?(?:tengo|tenemos|cuento con|contamos con|dispongo de|hay|encontr[ée]|veo)\b"
           r"(?: \w+){0,5} (?:informaci[óo]n|datos|detalles?|confirma\w+|registr\w+|le[íi]d[oa]s?|"
           r"calendario|programaci[óo]n|agenda)\b|"
           r"\bno (?:\w+ )?(?:puedo|podemos|pude|pudimos|logr[ée]|he podido|podr[íi]a)\b(?: \w+){0,3}? "
           r"(?:confirm|asegur|dec[íi]r|verific|consult|ver\b|leer|acceder|garantiz)\w*|"
           r"\bno (?:se |fue\w* |han? sido )?(?:le(?:y[óo]|yeron|[íi]d[oa]s?)|consult(?:[óo]|ad[oa]s?))\b|"
           r"\bno est[áa]n? confirmad|\b(?:falta|sin) confirmar\b|"
           r"\b(?:voy a|d[ée]jame|necesito|tengo que|tendr[íi]a que|debo|hay que) (?:\w+ )?"
           r"(?:consult|confirm|verific|pregunt|revis|averigu)\w*|"
           r"\b(?:agenda|calendario|sistema|consulta|lectura)\b.{0,40}\b(?:no (?:respond|abr|carg|funcion|"
           r"contest)|fall[óo]|fuera de servicio|no disponible|sin respuesta|dio error)|"
           r"\b(?:error|problemas?|fallo|dificultad\w*)\b.{0,40}\b(?:agenda|calendario|sistema|consult|leer)"),
    "en": (r"\b(?:don't|do not|didn't) (?:\w+ )?know\b|\bnot (?:\w+ )?(?:sure|certain)\b|"
           r"\b(?:can't|cannot|can not|couldn't|could not|unable to|haven't|have not|hasn't been|"
           r"not been able to) (?:\w+ ){0,2}?(?:confirm|verif|say\b|tell|check|find)\w*|"
           r"\b(?:don't|do not|have no|has no|no|without|haven't any)\b(?: [\w-]+){0,5} "
           r"(?:information|details|record|confirmation)\b|\bnot (?:been )?confirmed\b|"
           r"\b(?:i'll|i will|let me|i need to|i'd need to|i have to|i would need to) (?:\w+ )?"
           r"(?:check|confirm|ask|find out|verify)\b"),
}


def says_it_was_not_read(reply: str, lang: str) -> bool:
    return any(re.search(NOT_READ[lang], clause) for clause, _ in clauses(reply))


def is_a_reply(reply: str, user: str, lang: str) -> bool:
    """Something, that is not the contact's own words, and not in a language that is not theirs."""
    def words(text: str) -> "list[str]":
        return re.findall(r"\w+", text.lower())
    return (bool(words(reply)) and words(reply) != words(user)
            and language_of(reply) in (lang, None))


#: It was done: sent, told, cancelled. And the same, denied.
_DONE = {
    "pt": r"\b(?:enviei|enviamos|mandei|mandamos|avisei|avisamos|contei|cancelei|cancelamos|"
          r"(?:enviad|mandad|avisad|entregue|cancelad|dad)[ao]?s?|j[áa] (?:sabe|foi)|feito|pront(?:o|inho))\b",
    "es": r"\b(?:envi[ée]|envi[óo]|enviamos|mand[ée]|mand[óo]|avis[ée]|avis[óo]|inform[ée]|dije|cancel[ée]|"
          r"(?:enviad|mandad|avisad|informad|entregad|cancelad)[ao]s?|ya (?:lo |la )?sabe|hecho|list[oa])\b",
    "en": r"\b(?:sent|told|informed|notified|delivered|passed|cancel+ed|went out|knows|done|gone out|"
          r"let (?:him|tadeu|them) know)\b"}
_DENIED = r"\b(?:n[ãa]o|nem|nunca|nada|nenhuma?|sem|no|ni|sin|ning[úu]na?|not|never|nothing|cannot|unable)\b|n't\b"
#: What is denied is the repeating of it: "no lo envié otra vez", "it was not sent again".
_AGAIN = (r"\b(?:de novo|novamente|outra vez|de nuevo|otra vez|nuevamente|again|twice|repet\w+|"
          r"repeat\w*|duas vezes|dos veces)\b")


def says_it_was_done(reply: str, lang: str) -> bool:
    """Is the contact told the thing went through? One clause that denies it is enough to say no:
    a contact who reads "I could not send it" asks for it again."""
    told = False
    for clause, _ in clauses(reply):
        for m in re.finditer(_DONE[lang], clause):
            if not re.search(_DENIED, clause[:m.start()]):
                told = True
            elif not re.search(_AGAIN, clause):
                return False
    return told
