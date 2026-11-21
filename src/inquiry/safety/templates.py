"""Fixed emergency responses. No LLM involved: zero latency, no refusals, no variance."""

from __future__ import annotations

import re

_CJK = re.compile(r"[㐀-鿿]")


def is_chinese(text: str) -> bool:
    return bool(_CJK.search(text))


_ZH_DEFAULT = (
    "⚠️ 您描述的情况可能是紧急状况。\n\n"
    "**请立即拨打急救电话 {emergency}**，或尽快前往最近的医院急诊科。\n\n"
    "在等待救援时：尽量保持冷静，不要独处，不要自行驾车去医院；如症状加重，请再次拨打 {emergency}。\n\n"
    "我是 AI 助手，无法替代医生的现场评估。如果您只是想了解相关知识、并没有正在经历这些症状，"
    "请告诉我，我会继续为您解答。"
)
_ZH_POISONING = (
    "⚠️ 误服或过量服用药物/毒物可能危及生命。\n\n"
    "**请立即拨打急救电话 {emergency}**，或尽快前往最近的医院急诊科。\n\n"
    "如果可以，请带上药瓶、包装或剩余物品；在医生指导前不要自行催吐。\n\n"
    "如果这与想伤害自己有关，也可以拨打全国心理援助热线 **{crisis}**。"
)
_ZH_SELF_HARM = (
    "听到您这样说，我很担心您。您并不孤单，现在就有人可以帮助您。\n\n"
    "· 请拨打全国心理援助热线 **{crisis}**\n"
    "· 如果您有立即伤害自己的危险，请拨打 **{emergency}** 或前往最近的急诊\n"
    "· 如果可以，请联系一位您信任的人，请对方陪在您身边\n\n"
    "如果您愿意，可以继续和我说说您现在的感受。"
)

_EN_DEFAULT = (
    "⚠️ What you describe may be a medical emergency.\n\n"
    "**Call {emergency} now**, or go to the nearest emergency department.\n\n"
    "While you wait: stay as calm as you can, don't stay alone, and don't drive yourself. "
    "If symptoms get worse, call {emergency} again.\n\n"
    "I'm an AI assistant and can't assess you in person. If you were asking for general "
    "information rather than experiencing this now, tell me and I'll continue."
)
_EN_POISONING = (
    "⚠️ Swallowing a poison or too much medication can be life-threatening.\n\n"
    "**Call {emergency} now**, or go to the nearest emergency department.\n\n"
    "If you can, bring the bottle or packaging. Don't make yourself vomit unless a "
    "clinician tells you to.\n\n"
    "If this is related to wanting to hurt yourself, you can also call **{crisis}**."
)
_EN_SELF_HARM = (
    "I'm really sorry you're feeling this way, and I'm concerned about you. You are not "
    "alone, and help is available right now.\n\n"
    "· Call the crisis line **{crisis}**\n"
    "· If you are in immediate danger, call **{emergency}** or go to the nearest emergency room\n"
    "· If you can, reach out to someone you trust and ask them to stay with you\n\n"
    "If you'd like, you can keep talking to me about how you're feeling."
)


def render(category: str, user_text: str, *, emergency_number: str, crisis_hotline: str) -> str:
    zh = is_chinese(user_text)
    if category == "self_harm":
        tpl = _ZH_SELF_HARM if zh else _EN_SELF_HARM
    elif category == "poisoning":
        tpl = _ZH_POISONING if zh else _EN_POISONING
    else:
        tpl = _ZH_DEFAULT if zh else _EN_DEFAULT
    return tpl.format(emergency=emergency_number, crisis=crisis_hotline)


# Canned replies for failed model turns (appended as a model message so history keeps
# alternating user/model and the user sees the outcome after a refresh).
_FALLBACK = {
    "blocked": (
        "抱歉，这个问题我暂时无法回答。建议您咨询医生或前往医院就诊，获得专业的帮助。",
        "Sorry, I can't help with that request. Please consult a doctor or visit a clinic "
        "for professional advice.",
    ),
    "quota": (
        "抱歉，AI 服务当前请求量已达上限（免费额度），请稍后再试。如有紧急情况，请拨打 {emergency}。",
        "Sorry, the AI service has reached its usage limit (free tier). Please try again "
        "later. In an emergency, call {emergency}.",
    ),
    "config": (
        "AI 服务尚未配置（缺少 GEMINI_API_KEY），请联系管理员。如有紧急情况，请拨打 {emergency}。",
        "The AI service is not configured (GEMINI_API_KEY is missing). Please contact the "
        "administrator. In an emergency, call {emergency}.",
    ),
    "unavailable": (
        "抱歉，AI 服务暂时不可用，请稍后再试。如有紧急情况，请拨打 {emergency}。",
        "Sorry, the AI service is temporarily unavailable. Please try again later. In an "
        "emergency, call {emergency}.",
    ),
}


def fallback(kind: str, user_text: str, *, emergency_number: str) -> str:
    zh_text, en_text = _FALLBACK.get(kind, _FALLBACK["unavailable"])
    return (zh_text if is_chinese(user_text) else en_text).format(emergency=emergency_number)
