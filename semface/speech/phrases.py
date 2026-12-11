"""The short phrases of a call, translated from a table.

NLLB was trained on whole sentences and does badly on one or two words: it adds to them ("Hello." -> "Hola. ¿Cómo
estás?", "Thank you." -> "Gracias. Gracias.") or gets them wrong ("No." -> "Je ne sais pas."). In the first two-laptop
call (11 Dec 2026) that was nearly every phrase, and the voice then had to hurry through the extra words. So a sentence
made only of phrases in this table ("No, thank you.", "Hello, good morning.") never reaches the model, and what the
model makes of other short sentences is kept to one sentence (`one_sentence`).

English, Spanish and French; the first form in each cell is the translation given, the rest are only recognised. In
conversation `tú` / `tu`, as between friends, where a phrase cannot avoid the choice.
"""
from __future__ import annotations

import re

LANGUAGES = ("en", "es", "fr")

_TABLE = """
Hello. | Hola. | Bonjour. / Allô.
Hello? | ¿Hola? / ¿Aló? / ¿Bueno? | Allô ?
Hi. / Hey. / Hi there. / Hello there. | Hola. | Salut. / Coucou.
Good morning. | Buenos días. / Buen día. | Bonjour.
Good afternoon. | Buenas tardes. | Bonjour. / Bon après-midi.
Good evening. | Buenas noches. / Buenas. | Bonsoir.
Good night. | Buenas noches. | Bonne nuit.
Welcome. | Bienvenidos. / Bienvenido. / Bienvenida. | Bienvenue.
Goodbye. / Good bye. | Adiós. | Au revoir.
Bye. / Bye-bye. / Bye bye. | Adiós. / Chao. / Chau. | Au revoir. / Ciao.
See you. / See you later. / See you soon. | Hasta luego. / Nos vemos. / Hasta pronto. | À bientôt. / À plus. / À plus tard.
See you tomorrow. | Hasta mañana. / Nos vemos mañana. | À demain.
Have a nice day. / Have a good day. | Que tengas un buen día. | Bonne journée.
Take care. | Cuídate. | Prends soin de toi.
Thank you. / Thanks. | Gracias. | Merci.
Thank you very much. / Thank you so much. / Thanks a lot. / Many thanks. | Muchas gracias. | Merci beaucoup.
You're welcome. / You are welcome. | De nada. | De rien. / Je t'en prie. / Je vous en prie.
No problem. | No hay problema. / Ningún problema. | Pas de problème. / Pas de souci.
No worries. / Don't worry. | No te preocupes. / No se preocupe. | Ne t'inquiète pas. / Ne vous inquiétez pas.
Please. | Por favor. | S'il te plaît. / S'il vous plaît.
Sorry. / I'm sorry. / I am sorry. | Lo siento. / Lo lamento. | Désolé. / Désolée. / Je suis désolé. / Je suis désolée.
Sorry? / Pardon? / Pardon me? | ¿Perdón? / ¿Cómo? | Pardon ?
Excuse me. | Disculpa. / Disculpe. / Perdón. / Perdona. | Excuse-moi. / Excusez-moi. / Pardon.
Yes. | Sí. | Oui.
Yeah. / Yep. / Yup. | Sí. | Ouais.
Yes? | ¿Sí? | Oui ?
No. / Nope. | No. | Non.
No? | ¿No? | Non ?
Okay. / OK. / O.K. | Vale. / De acuerdo. / Okay. / OK. | D'accord. / Okay. / OK.
Okay? | ¿Vale? / ¿De acuerdo? | D'accord ?
All right. / Alright. | Está bien. / Muy bien, vale. | Très bien. / C'est bon.
Right. / That's right. / Exactly. / Correct. / That's correct. | Exacto. / Así es. / Correcto. / Eso es. | Exactement. / C'est ça. / Tout à fait. / Exact.
Sure. / Of course. / Certainly. / Absolutely. | Claro. / Por supuesto. / Claro que sí. / Desde luego. | Bien sûr. / Bien sûr que oui. / Absolument.
Maybe. / Perhaps. | Quizás. / Tal vez. / Quizá. / A lo mejor. | Peut-être.
I think so. | Creo que sí. | Je crois. / Je pense.
I don't think so. | Creo que no. / No lo creo. | Je ne crois pas. / Je ne pense pas.
I hope so. | Espero que sí. / Eso espero. | J'espère.
I don't know. / I do not know. | No lo sé. / No sé. | Je ne sais pas. / Je sais pas.
I know. | Lo sé. / Ya lo sé. | Je sais.
I understand. / I see. / Got it. / I got it. | Entiendo. / Ya entiendo. / Ya veo. / Entendido. / Comprendo. | Je comprends. / Je vois. / Compris.
I don't understand. / I do not understand. | No entiendo. / No lo entiendo. / No comprendo. | Je ne comprends pas. / Je comprends pas.
I agree. | Estoy de acuerdo. | Je suis d'accord.
I forgot. | Se me olvidó. / Lo olvidé. | J'ai oublié.
Good. | Bien. / Bueno. | Bien. / Bon.
Very good. | Muy bien. | Très bien.
Great. / That's great. / It's great. | Genial. / Es genial. / Qué bien. | Super. / Génial. / C'est super. / C'est génial.
Perfect. / That's perfect. | Perfecto. | Parfait. / C'est parfait.
Excellent. | Excelente. | Excellent.
Wonderful. | Maravilloso. | Merveilleux. / Magnifique.
Cool. | Qué guay. / Qué chévere. | Cool.
Wow. | Guau. / Vaya. | Waouh.
Not bad. | No está mal. | Pas mal.
Congratulations. | Felicidades. / Enhorabuena. | Félicitations.
Good luck. | Buena suerte. / Suerte. | Bonne chance.
Happy birthday. | Feliz cumpleaños. | Joyeux anniversaire. / Bon anniversaire.
Oh. | Oh. | Oh.
Oh dear. / Oh my God. / Oh my goodness. | Dios mío. / Ay, Dios mío. / Madre mía. | Oh mon Dieu. / Mon Dieu.
What? | ¿Qué? | Quoi ?
Who? | ¿Quién? | Qui ?
Where? | ¿Dónde? | Où ?
When? | ¿Cuándo? | Quand ?
Why? | ¿Por qué? | Pourquoi ?
Why not? | ¿Por qué no? | Pourquoi pas ?
How? | ¿Cómo lo hago? | Comment ?
How much? | ¿Cuánto? | Combien ?
Really? | ¿De verdad? / ¿En serio? | Vraiment ? / C'est vrai ?
Seriously? | ¿En serio? | Sérieusement ?
And you? / What about you? / How about you? | ¿Y tú? / ¿Y usted? / ¿Qué hay de ti? | Et toi ? / Et vous ?
How are you? / How are you doing? | ¿Cómo estás? / ¿Cómo está? / ¿Qué tal? / ¿Cómo te va? | Comment ça va ? / Ça va ? / Comment vas-tu ? / Comment allez-vous ?
I'm fine. / I'm good. / I am fine. / I'm okay. / I'm well. | Estoy bien. | Je vais bien. / Ça va. / Ça va bien.
I'm fine, thank you. / I'm good, thank you. / I'm fine, thanks. / Fine, thank you. | Estoy bien, gracias. / Bien, gracias. / Muy bien, gracias. | Ça va bien, merci. / Je vais bien, merci. / Ça va, merci. / Bien, merci. / Très bien, merci.
Nice to meet you. / Pleased to meet you. | Mucho gusto. / Encantado. / Encantada. / Encantado de conocerte. / Encantada de conocerte. | Enchanté. / Enchantée. / Ravi de te rencontrer.
What is your name? / What's your name? | ¿Cómo te llamas? / ¿Cómo se llama? / ¿Cuál es tu nombre? | Comment tu t'appelles ? / Comment t'appelles-tu ? / Comment vous appelez-vous ? / Tu t'appelles comment ?
Where are you? | ¿Dónde estás? / ¿Dónde está? | Où es-tu ? / Tu es où ? / Où êtes-vous ? / T'es où ?
Where are you from? | ¿De dónde eres? | D'où viens-tu ? / Tu viens d'où ?
How old are you? | ¿Cuántos años tienes? | Quel âge as-tu ? / Tu as quel âge ?
What time is it? | ¿Qué hora es? | Quelle heure est-il ? / Il est quelle heure ?
What are you doing? | ¿Qué estás haciendo? / ¿Qué haces? | Qu'est-ce que tu fais ? / Tu fais quoi ?
What happened? | ¿Qué pasó? / ¿Qué ha pasado? | Qu'est-ce qui s'est passé ?
What's up? | ¿Qué pasa? / ¿Qué onda? | Quoi de neuf ?
What is this? / What's this? | ¿Qué es esto? | C'est quoi, ça ? / Qu'est-ce que c'est ?
Who are you? | ¿Quién eres? | Qui es-tu ? / Tu es qui ?
Can you hear me? / Do you hear me? | ¿Me oyes? / ¿Me escuchas? / ¿Puedes oírme? / ¿Me puedes oír? | Tu m'entends ? / Vous m'entendez ? / Est-ce que tu m'entends ?
I can hear you. / I hear you. | Te oigo. / Te escucho. / Puedo oírte. | Je t'entends. / Je vous entends.
I can't hear you. / I cannot hear you. / I don't hear you. | No te oigo. / No te escucho. / No puedo oírte. | Je ne t'entends pas. / Je t'entends pas. / Je ne vous entends pas.
Can you see me? | ¿Me ves? / ¿Puedes verme? / ¿Me puedes ver? | Tu me vois ? / Vous me voyez ? / Est-ce que tu me vois ?
I can see you. / I see you. | Te veo. / Puedo verte. | Je te vois. / Je vous vois.
I can't see you. / I cannot see you. | No te veo. / No puedo verte. | Je ne te vois pas. / Je te vois pas.
Are you there? | ¿Estás ahí? | Tu es là ? / T'es là ? / Vous êtes là ?
I'm here. / I am here. | Aquí estoy. / Estoy aquí. | Je suis là. / Je suis ici.
Can you repeat that? / Can you repeat? / Say that again. / Come again? / Can you say that again? | ¿Puedes repetirlo? / ¿Puedes repetir? | Tu peux répéter ? / Vous pouvez répéter ?
Speak slowly. / Speak slowly, please. | Habla despacio, por favor. / Más despacio, por favor. | Parle lentement, s'il te plaît. / Plus lentement, s'il te plaît.
Wait. | Espera. / Espere. | Attends. / Attendez.
Wait a minute. / Wait a moment. / One moment. / One moment, please. / Just a moment. / Just a minute. / One minute. / One second. / Hold on. | Un momento. / Espera un momento. / Un segundo. | Un instant. / Un moment. / Une minute. / Une seconde. / Attends une minute.
Stop. | Para. / Alto. / Detente. | Arrête. / Arrêtez. / Stop.
Look. | Mira. | Regarde. / Regardez.
Listen. | Escucha. / Oye. | Écoute. / Écoutez.
Come here. | Ven aquí. / Ven acá. | Viens ici.
Let's go. | Vamos. / Vámonos. | Allons-y. / On y va.
Let's start. / Let's begin. | Empecemos. / Comencemos. | On commence. / Commençons.
Are you ready? / Ready? | ¿Listo? / ¿Estás listo? / ¿Estás lista? | Prêt ? / Tu es prêt ? / Tu es prête ?
I'm ready. | Estoy listo. / Estoy lista. | Je suis prêt. / Je suis prête.
Help. | Ayuda. / Socorro. | À l'aide. / Au secours.
Today. | Hoy. | Aujourd'hui.
Tomorrow. | Mañana. | Demain.
Yesterday. | Ayer. | Hier.
Now. | Ahora. | Maintenant.
Later. | Más tarde. / Luego. | Plus tard.
Here. | Aquí. / Acá. | Ici.
There. | Ahí. / Allí. / Allá. | Là. / Là-bas.
Again. | Otra vez. / De nuevo. | Encore. / Encore une fois.
Me too. | Yo también. | Moi aussi.
Me neither. | Yo tampoco. | Moi non plus.
Nothing. | Nada. | Rien.
I love you. | Te quiero. / Te amo. | Je t'aime.
I miss you. | Te extraño. / Te echo de menos. | Tu me manques.
It's true. / That's true. | Es verdad. / Es cierto. | C'est vrai.
It doesn't matter. / Never mind. | No importa. | Ce n'est pas grave. / C'est pas grave. / Peu importe. / Tant pis.
It works. | Funciona. | Ça marche. / Ça fonctionne.
It doesn't work. / It's not working. | No funciona. | Ça ne marche pas. / Ça marche pas.
One. | Uno. | Un.
Two. | Dos. | Deux.
Three. | Tres. | Trois.
Four. | Cuatro. | Quatre.
Five. | Cinco. | Cinq.
"""

_WORDS = re.compile(r"[^\w\s']")
MAX_SHORT_WORDS = 6  # a source sentence this short gets one sentence from the model


def _key(text: str) -> str:
    """Case and punctuation do not matter, except whether it is a question."""
    t = text.strip().lower().replace("’", "'").replace("-", " ")
    return " ".join(_WORDS.sub(" ", t).split()) + ("?" if t.endswith("?") else "")


def _load() -> dict[str, dict[str, dict[str, str]]]:
    """{source language: {key: {target language: phrase}}}; the first row that has a phrase wins."""
    out: dict[str, dict[str, dict[str, str]]] = {lang: {} for lang in LANGUAGES}
    for row in _TABLE.strip().splitlines():
        cells = [[p.strip() for p in cell.split(" / ")] for cell in row.split(" | ")]
        if len(cells) != len(LANGUAGES):
            raise ValueError(f"phrase table row {row!r}")
        first = {lang: cell[0] for lang, cell in zip(LANGUAGES, cells)}
        for lang, cell in zip(LANGUAGES, cells):
            for phrase in cell:
                out[lang].setdefault(_key(phrase), first)
    return out


_PHRASES = _load()


def _phrase(text: str, source: str, target: str) -> str | None:
    table = _PHRASES[source]
    key = _key(text)
    # Whisper leaves out a question mark more often than it invents one
    row = table.get(key) or (table.get(key[:-1]) if key.endswith("?") else table.get(key + "?"))
    return row[target] if row and key.strip("?") else None


def lookup(sentence: str, source: str, target: str) -> str | None:
    """The translation of a sentence made only of phrases in the table, else None."""
    if source not in LANGUAGES or target not in LANGUAGES or source == target:
        return None
    whole = _phrase(sentence, source, target)
    if whole is not None:
        return whole
    parts = [p for p in re.split(r"[,;]", sentence) if p.strip()]
    if not 2 <= len(parts) <= 4:
        return None
    end = sentence.strip()[-1]
    done = []
    for i, part in enumerate(parts):
        p = _phrase(part + (end if end in "?!" and i + 1 == len(parts) else ""), source, target)
        if p is None or ("?" in p and i + 1 < len(parts)):
            return None
        done.append(p)
    out = done[0].rstrip(".")
    for p in done[1:]:
        body = p.rstrip(".") if p is not done[-1] else p
        # "Bonjour, je vais bien": a phrase in the middle starts small, unless it is a name or a question mark follows
        out += ", " + (body if body[:1] in "¿¡" else body[:1].lower() + body[1:])
    return out


_SENTENCE = re.compile(r"(?<=[.!?…])\s+")
_REPEAT = re.compile(r"^(.{2,}?)[,.!?]?\s+\1([.!?]?)$", re.IGNORECASE)


def one_sentence(source: str, translation: str) -> str:
    """What the model made of one short source sentence, without what it added after it."""
    if len(source.split()) > MAX_SHORT_WORDS:
        return translation
    text = translation.strip()
    if text.startswith("- "):  # subtitle dialogue
        text = text[2:].lstrip()
    text = _SENTENCE.split(text)[0].strip() or text
    twice = _REPEAT.match(text.lstrip("¿¡"))  # "Por favor, por favor."
    if twice and not _REPEAT.match(source.strip().lstrip("¿¡")):
        lead = text[: len(text) - len(text.lstrip("¿¡"))]
        text = lead + twice.group(1).rstrip(",. ") + twice.group(2)
    return text
