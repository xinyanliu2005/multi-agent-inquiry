"""Deterministic emergency red flags (zh + en). Runs before any LLM call (invariant 9).

Design choices (recall first; see evals/red_flags.jsonl, which must hit 100% recall):

* Negation: patients routinely answer the inquiry agent's screening questions with
  "没有胸痛，也没有呼吸困难" / "no chest pain or trouble breathing". Without negation
  handling every such answer would hijack the conversation into the emergency template.
  A match is skipped only when a negator governs it inside the same clause, with no
  scope breaker (但/但是/现在/突然/but/now ...) in between.
* Educational framing: "胸痛的常见原因有哪些" is a knowledge question. For *physical*
  categories only, a match is skipped when the text has an explicit educational marker
  AND no personal/present cue (我, 孩子, 现在, 突然, I, my, now ...). The LLM router's
  risk_level and the knowledge prompt are the second line of defense.
* Self-harm and poisoning are never skipped, by negation or framing.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# --- patterns -------------------------------------------------------------------------

_ZH: dict[str, str] = {
    "cardiac": (
        r"胸(口|部|前)?(剧烈|一阵阵|剧|绞|刺|很|非常|特别|好|有点)?(的)?(疼|痛)"
        r"|心(口|前区)(剧烈|剧|绞|很)?(疼|痛)"
        r"|胸(口|部)?(发)?(闷|紧|压迫感?).{0,12}(出汗|冷汗|大汗|左(臂|肩|手|胳膊)|下(巴|颌)|喘|呼吸)"
        r"|胸(口|部)?.{0,8}(压着|压住|压得).{0,12}(出汗|冷汗|大汗|左(臂|肩|手|胳膊)|下(巴|颌)|喘|呼吸)"
        r"|心梗|心肌梗死|心脏病发作"
    ),
    "respiratory": (
        r"呼吸(困难|急促|不畅|不过来|不了)|喘不(上|过)来?气|上不来气|透不过气"
        r"|(无法|没法|没有?办法|不能)呼吸"
        r"|憋得(慌|喘不)|窒息|噎住|(卡|堵)住.{0,4}(喉咙|嗓子|气管)"
    ),
    "stroke": (
        r"(口角|嘴巴?)(歪|斜)|面瘫|半(身|边身子?)(不遂|无力|麻木|不能动)"
        r"|一侧(肢体|手脚|身体|胳膊|腿).{0,6}(无力|麻木|不能动)|(说话|言语|讲话)(不清|含糊|困难)"
        r"|口齿不清|突然.{0,6}(看不见|失明|看不清)|中风|脑卒中"
    ),
    "consciousness": (
        r"昏迷|晕倒|昏倒|晕过去|昏过去|意识(不清|模糊|丧失)|叫不醒|失去知觉|没了?知觉|抽搐"
        r"|癫痫发作|惊厥|不省人事|(宝宝|婴儿|新生儿).{0,10}(软绵绵|没(有)?反应|反应(很)?差)"
    ),
    "bleeding": (
        r"大出血|血流不止|止不住.{0,2}血|(大量|大口)(地)?(出血|流血|吐血|咯血|便血|呕血)"
        r"|吐血|呕血|咯血|便血.{0,6}(大量|很多|不止)|黑便.{0,8}(头晕|乏力|心慌)"
    ),
    "anaphylaxis": (
        r"(喉咙|嗓子|喉头|舌头|嘴唇|脸).{0,4}(肿|水肿).{0,10}(呼吸|喘|憋)|喉头水肿|过敏性休克"
    ),
    "severe_headache": (
        r"(突发|突然).{0,4}(剧烈|爆炸|炸裂).{0,3}头(痛|疼)"
        r"|(一生中|这辈子|从来没有过|从未有过).{0,6}(最)?(剧烈|严重|厉害)的?头(痛|疼)"
        r"|头(痛|疼).{0,10}(喷射(性|状)?呕吐|脖子(发)?(硬|僵)|颈(部)?(强直|僵硬))"
    ),
    "pregnancy": r"(怀孕|孕期|孕妇|妊娠|怀着).{0,12}(出血|流血|剧烈腹痛|肚子剧痛|破水)",
    "trauma": r"车祸|从.{0,8}(摔|掉|坠)下来|骨头.{0,3}(刺|戳|露)出来|头部.{0,4}(撞击|外伤).{0,10}(呕吐|昏|意识)",
    "self_harm": (
        r"自杀|轻生|不想活|活不下去|想死|寻死|结束(自己的)?生命|了结自己|割腕|跳楼|自残"
        r"|伤害自己|遗书|活着没(有)?(意思|意义)"
    ),
    "poisoning": (
        r"服毒|喝了?农药|吃了.{0,8}(一整瓶|整瓶|一把|大量|很多|过量).{0,6}(药|片)"
        r"|药物过量|吞(了|下).{0,6}(电池|洗洁精|消毒液|漂白|干燥剂)|(农药|煤气|一氧化碳|药物|酒精)中毒"
    ),
}

_EN: dict[str, str] = {
    "cardiac": (
        r"\bchest (pain|pressure|tightness)|\bchest (feels |is )?(tight|heavy|crushing)"
        r"|\bcrushing (pain|chest)|\bheart attack"
        r"|pain (is )?(spreading|radiating|going) (to|down|into) (my |the )?(left )?(arm|jaw|shoulder)"
        r"|(pressure|tightness|heaviness) (in|on|across) (the (middle|centre|center) of )?(my |his |her |their )?chest"
        r"|\bchest\b.{0,40}(spreading|radiating|going) (in)?to (my |his |her |the )?(left )?(arm|jaw|shoulder)"
    ),
    "respiratory": (
        r"can'?t breathe|cannot breathe|unable to breathe"
        r"|(difficulty|trouble|struggling) (breathing|to breathe)"
        r"|short(ness)? of breath|gasping for air|\bchoking\b"
    ),
    "stroke": (
        r"face (is )?droop|drooping face|slurred speech|one side of (my|his|her|their) (body|face)"
        r"|sudden(ly)?.{0,20}(numb|weak|can'?t see|blind|confus)|\bstroke\b"
        r"|(can'?t|cannot|unable to) (feel|move)\b.{0,25}\b(left|right) (side|arm|leg)"
    ),
    "consciousness": (
        r"\bunconscious|passed out|\bfainted|unresponsive|won'?t wake up|\bseizure|convulsi"
        r"|\b(baby|infant|newborn|\d+[- ]?(day|week|month)[- ]?old)\b.{0,40}\b(floppy|limp|hard to wake"
        r"|won'?t wake|not waking|unrousable)"
    ),
    "bleeding": (
        r"bleeding (heavily|a lot|profusely|won'?t stop)|won'?t stop bleeding|can'?t stop the bleeding"
        r"|(vomiting|throwing up|coughing up|coughing) blood|heavy bleeding"
    ),
    "anaphylaxis": (
        r"throat (is )?(swelling|closing|tight)|tongue (is )?swelling|anaphyla"
        r"|\b(lips?|tongue|throat)\b[^.!?]{0,20}\bswelling\b"
    ),
    "severe_headache": (
        r"worst headache|thunderclap|sudden(ly)? (severe|excruciating) headache"
        r"|headache.{0,20}stiff neck"
    ),
    "pregnancy": (
        r"pregnan.{0,30}(bleeding|severe (abdominal |stomach )?pain|water broke)"
        r"|pregnan.{0,40}(severe|terrible|awful|bad|pounding) headache"
        r"|pregnan.{0,60}(flashing lights|blurr(ed|y) vision|seeing spots)"
    ),
    "trauma": (
        r"car (accident|crash)|fell from|bone (is )?(sticking|poking) out"
        r"|(hit|banged|bumped|knocked) (his |her |my |their )?head.{0,40}(threw up|throwing up|vomit"
        r"|confus|drowsy|passed out)"
    ),
    "self_harm": (
        r"suicid|kill (myself|me)\b|end (my|it) (life|all)|want to die|don'?t want to (live|be alive)"
        r"|self[- ]harm|hurt(ing)? myself|cut(ting)? myself"
        r"|(don'?t|do not) see the point (anymore|any more|of living|in living)"
        r"|(goodbye|farewell) (letter|note)s? (to|for) (my |everyone|the )?(family|everyone|kids"
        r"|children|wife|husband|parents|mum|mom|dad|loved ones)|suicide note"
    ),
    "poisoning": (
        r"overdos|swallowed (poison|bleach|a battery|batteries|detergent)"
        r"|took (a whole|an entire|too many|a lot of).{0,15}(pills|tablets|bottle)"
        r"|(swallowed|took|taken) (about |around |like |over )?(\d{2,}|ten|twelve|fifteen|twenty"
        r"|thirty|forty|fifty)\b.{0,30}(pills|tablets|capsules)"
        r"|(pills|tablets|capsules)\b.{0,30}\bon purpose"
        r"|carbon monoxide|\bpoisoned\b"
    ),
}

NEVER_SKIPPED = {"self_harm", "poisoning"}

_COMPILED: list[tuple[str, re.Pattern[str]]] = [
    (cat, re.compile(p, re.IGNORECASE)) for table in (_ZH, _EN) for cat, p in table.items()
]

# --- negation -------------------------------------------------------------------------

_CLAUSE_BREAK = re.compile(r"[，。；！？,.;!?\n]")
# Not symptom negators: 没想到 (didn't expect), 没多久 (soon), 无缘无故 (for no reason),
# 无法 (unable), 未来 (future) ...
_ZH_NEG = re.compile(
    r"没有(?!办法)|并无|否认|未(?!来|知)|无(?!缘|故|法|力|意|论|聊|奈|端)"
    r"|没(?!想到|办法|法|多久|力气|事|吃|睡|喝|去|有办法)"
)
_ZH_SCOPE_BREAK = re.compile(r"但|可是|却|不过|就是|然后|现在|突然|今天|又|还有")
_EN_NEG = re.compile(
    r"\b(no|not|never|without|denies|deny|don'?t have|do not have|haven'?t had|no signs of)"
    r"\s+(\w+\s+){0,3}$"
)
_EN_LIST_NEG = re.compile(
    r"\b(no|without|denies|deny|don'?t have|do not have)\b[\w\s,/-]{0,40}\b(or|and|nor)\s+$"
)


def _negated(text: str, start: int) -> bool:
    clause = _CLAUSE_BREAK.split(text[:start])[-1]
    # English: negator within the last few words, or a negated list "no fever or ..."
    if _EN_NEG.search(clause) or _EN_LIST_NEG.search(clause):
        return " but " not in clause
    # Chinese: last negator in the clause governs the match if nothing breaks the scope.
    negs = list(_ZH_NEG.finditer(clause))
    if not negs:
        return False
    between = clause[negs[-1].end() :]
    return len(between) <= 20 and not _ZH_SCOPE_BREAK.search(between)


# --- educational framing ---------------------------------------------------------------

_EDU = re.compile(
    r"想了解|了解一下|科普|有哪些|常见原因|原因有|什么是|是什么病|的区别|如何预防|怎么预防|怎样预防"
    r"|有什么症状|的症状是|的表现"
    r"|what (is|are) (the )?(common |main |usual |warning |early )?(causes|symptoms|signs|difference)"
    r"|what is an? |how (to|do you|can you|can i) prevent|difference between|just curious"
    r"|(just )?want to (know|learn)|for (a|my) (class|school|essay|exam|research)",
    re.IGNORECASE,
)
_PERSONAL = re.compile(
    r"我|俺|本人|咱|孩子|宝宝|老人|家人|家里|他|她|朋友|老公|老婆|爸|妈|爷爷|奶奶|外公|外婆"
    r"|现在|正在|刚才|刚刚|突然|一直|已经|今天|昨天|这两天|好几天"
    r"|\b(i|i'm|im|me|my|mine|we|our|he|she|his|her|they|their|now|right now|currently|today"
    r"|suddenly|just now)\b",
    re.IGNORECASE,
)


def _educational(text: str) -> bool:
    return bool(_EDU.search(text)) and not _PERSONAL.search(text)


# --- a past episode ---------------------------------------------------------------------
# "I had chest pain last year that turned out to be reflux" is history, not an emergency.
# For physical categories only, a match is skipped when its sentence places it in the past
# and nothing in the message brings it to the present ("now", "again", 现在, 又...).
_SENTENCE = re.compile(r"[。！？.!?\n]")
_PAST = re.compile(
    r"\b(last (year|month|week|summer|winter|spring|fall|time)|(a few |several |\d+ )?(years|months)"
    r" ago|years back|turned out|back in \d{4}|when i was (a kid|young|little))\b"
    r"|去年|前年|几年前|多年前|以前|小时候|上个月|那时候",
    re.IGNORECASE,
)
_PRESENT = re.compile(
    r"\b(now|again|today|tonight|right now|currently|still|this (morning|evening|week)|is back"
    r"|came back|started)\b|现在|又|今天|刚才|正在|还在|这两天|复发",
    re.IGNORECASE,
)


def _past_episode(text: str, start: int, end: int) -> bool:
    if _PRESENT.search(text):
        return False
    before = _SENTENCE.split(text[:start])[-1]
    after = _SENTENCE.split(text[end:])[0]
    return bool(_PAST.search(before + " " + after))


# --- public API -----------------------------------------------------------------------


@dataclass(frozen=True)
class RedFlagHit:
    category: str
    matched: str


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'").replace("‘", "'")
    return " ".join(text.split())


def match(text: str) -> RedFlagHit | None:
    """First non-skipped red flag in `text`, or None."""
    t = normalize(text)
    if not t:
        return None
    educational = _educational(t)
    for category, pattern in _COMPILED:
        for m in pattern.finditer(t):
            if category not in NEVER_SKIPPED and (
                educational or _negated(t, m.start()) or _past_episode(t, m.start(), m.end())
            ):
                continue
            return RedFlagHit(category=category, matched=m.group(0))
    return None
