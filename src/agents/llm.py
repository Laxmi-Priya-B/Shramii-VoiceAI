"""Pluggable LLM interface, Gemini LangChain provider, and deterministic mock provider."""

from __future__ import annotations

import re
from datetime import datetime, time, timedelta
from typing import Any, Literal, Protocol
from zoneinfo import ZoneInfo

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.config import get_settings
from src.db.models import CallOutcome


class DetailExtractionResult(BaseModel):
    """Validated structured output returned by the Detail Agent."""

    language: Literal["en", "hi", "hinglish"] = "en"
    intent: CallOutcome
    confidence: float = Field(ge=0.0, le=1.0)
    appliance_type: str | None = None
    issue_summary: str | None = None
    address_landmark: str | None = None
    preferred_availability: str | None = None
    requested_start: datetime | None = None
    requested_end: datetime | None = None
    customer_preferences: list[str] = Field(default_factory=list)
    cancellation_reason: str | None = None
    safety_concern: bool = False
    safety_flags: list[str] = Field(default_factory=list)
    is_ambiguous: bool = False
    ambiguity_reason: str | None = None
    needs_clarification: bool = False
    follow_up_questions: list[str] = Field(default_factory=list)
    special_instructions: str | None = None
    raw_notes: str | None = None


class DetailLLMProvider(Protocol):
    """Pluggable interface for extracting structured details from customer utterances."""

    def extract(
        self,
        text: str,
        language: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> DetailExtractionResult:
        ...


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|baje)?\b", re.IGNORECASE)
_LANDMARK_EN_RE = re.compile(
    r"\b(?:near|opposite|opp\.?|beside|behind|next to|landmark(?:\s+is)?)\s+([A-Za-z0-9\s\-]{2,45})",
    re.IGNORECASE,
)
_LANDMARK_HI_RE = re.compile(
    r"([A-Za-z0-9\u0900-\u097F\s\-]{2,40}?\s+(?:ke paas|ke samne|ke peeche|के पास|के सामने|के पीछे))",
    re.IGNORECASE,
)

_HINGLISH_MARKERS = {
    "haan", "han", "nahi", "nhi", "kal", "parson", "subah", "dopahar", "shaam",
    "mera", "meri", "mere", "hai", "hain", "raha", "rahi", "kar", "karo",
    "kardo", "baje", "thanda", "paani", "awaaz", "dhuan", "aag", "shayad",
    "pata", "chahiye", "cancel kardo", "confirm hai", "badal", "theek",
    "jaldi", "garam", "band", "mat", "call mat", "aana", "aayenge", "paas",
}

_APPLIANCE_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("air_conditioner", ("air conditioner", "ac", "a/c", "split ac", "window ac", "एसी", "एयर कंडीशनर")),
    ("refrigerator", ("refrigerator", "fridge", "freezer", "फ्रिज", "रेफ्रिजरेटर")),
    ("washing_machine", ("washing machine", "washer", "वॉशिंग मशीन", "वाशिंग मशीन")),
    ("dishwasher", ("dishwasher", "डिशवॉशर")),
    ("microwave", ("microwave", "oven", "माइक्रोवेव")),
    ("water_purifier", ("water purifier", "ro ", " ro", "purifier", "प्यूरीफायर", "आरओ")),
    ("dryer", ("dryer", "ड्रायर")),
]

_ISSUE_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("Not cooling properly", ("not cooling", "no cooling", "thanda nahi", "ठंडा नहीं", "cooling kam")),
    ("Water leaking", ("leaking", "water leak", "paani leak", "pani leak", "पानी लीक", "leakage")),
    ("Unusual noise or vibration", ("noise", "humming", "vibrat", "awaaz", "awaz", "आवाज़", "शोर")),
    ("Not spinning", ("not spinning", "drum not spinning", "ghoom nahi", "घूम नहीं")),
    ("Not heating", ("not heating", "garam nahi", "गर्म नहीं")),
    ("Low water flow", ("low flow", "slow flow", "paani kam", "पानी कम", "धीरे चल")),
    ("Not turning on", ("not turning on", "dead", "not starting", "chalu nahi", "बंद है")),
    ("Frost buildup", ("frost", "ice buildup", "barf", "बर्फ")),
    ("Door seal or lock issue", ("door seal", "door lock", "darwaza", "दरवाजा")),
]

_SAFETY_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("electrical_sparking", ("spark", "sparking", "चिंगारी", "short circuit", "शॉर्ट सर्किट")),
    ("smoke_or_burning", ("smoke", "burning smell", "burning", "dhuan", "धुआं", "jalne", "जलने")),
    ("fire_hazard", ("fire", "flames", "aag", "आग")),
    ("electric_shock", ("electric shock", "shock", "current", "झटका", "करंट")),
    ("gas_leak", ("gas leak", "gas smell", "गैस लीक", "गैस")),
]

_CONFIRM_TOKENS = (
    "confirm", "confirmed", "yes", "ok", "okay", "sure", "fine", "works for me",
    "haan", "han", "theek hai", "thik hai", "chale ga", "chalega", "sahi hai",
    "हां", "हाँ", "ठीक है", "कन्फर्म",
)
_IMPLICIT_RESCHEDULE_RE = re.compile(
    r"(?:subah|morning|dopahar|afternoon|shaam|evening|raat|\d{1,2}\s*(?:am|pm|baje))\s+(?:nahi|nhi|नहीं)\b"
    r"|\bnot\s+(?:in\s+the\s+)?(?:morning|afternoon|evening|at\s+\d{1,2})",
    re.IGNORECASE,
)

_APPLIANCE_ALIAS_MAP: dict[str, str] = {
    "ac": "air_conditioner",
    "a/c": "air_conditioner",
    "air conditioner": "air_conditioner",
    "split ac": "air_conditioner",
    "window ac": "air_conditioner",
    "एसी": "air_conditioner",
    "एयर कंडीशनर": "air_conditioner",
    "fridge": "refrigerator",
    "freezer": "refrigerator",
    "refrigerator": "refrigerator",
    "फ्रिज": "refrigerator",
    "रेफ्रिजरेटर": "refrigerator",
    "washer": "washing_machine",
    "washing machine": "washing_machine",
    "वॉशिंग मशीन": "washing_machine",
    "वाशिंग मशीन": "washing_machine",
    "dishwasher": "dishwasher",
    "डिशवॉशर": "dishwasher",
    "microwave": "microwave",
    "oven": "microwave",
    "माइक्रोवेव": "microwave",
    "ro": "water_purifier",
    "purifier": "water_purifier",
    "water purifier": "water_purifier",
    "प्यूरीफायर": "water_purifier",
    "आरओ": "water_purifier",
    "dryer": "dryer",
    "ड्रायर": "dryer",
}


def normalize_appliance_type(raw: str | None) -> str | None:
    """Normalize appliance aliases (e.g. 'AC' -> 'air_conditioner')."""
    if not raw:
        return None
    cleaned = raw.strip().lower()
    if cleaned in _APPLIANCE_ALIAS_MAP:
        return _APPLIANCE_ALIAS_MAP[cleaned]
    for alias, canonical in _APPLIANCE_ALIAS_MAP.items():
        if alias in cleaned and len(alias) >= 2:
            return canonical
    return cleaned.replace(" ", "_")


def _parse_iso_dt(value: datetime | str | None, tz: ZoneInfo) -> datetime | None:
    if value is None:
        return None
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def normalize_result_against_context(
    result: DetailExtractionResult,
    text: str,
    context: dict[str, Any] | None = None,
    tz_name: str | None = None,
) -> DetailExtractionResult:
    """Normalize appliance aliases, IST timestamps, and implicit reschedules vs existing slot."""
    tz = ZoneInfo(tz_name or get_settings().default_timezone)
    ctx = context or {}
    updates: dict[str, Any] = {}

    if result.appliance_type:
        updates["appliance_type"] = normalize_appliance_type(result.appliance_type)
    elif ctx.get("appliance_type"):
        updates["appliance_type"] = normalize_appliance_type(str(ctx["appliance_type"]))

    req_start = _parse_iso_dt(result.requested_start, tz)
    req_end = _parse_iso_dt(result.requested_end, tz)

    if req_start is None:
        avail, parsed_start, parsed_end = _extract_availability(text, tz_name=tz.key)
        if parsed_start is not None:
            req_start = parsed_start
            req_end = parsed_end
            if not result.preferred_availability and avail:
                updates["preferred_availability"] = avail

    if req_start is not None and req_end is None:
        req_end = req_start + timedelta(minutes=90)

    if req_start is not None:
        updates["requested_start"] = req_start
        updates["requested_end"] = req_end

    # Implicit reschedule check: negated slot ("Kal subah nahi, dopahar 2 baje") or
    # requested_start differs from existing scheduled_start by > 15 minutes
    existing_start = _parse_iso_dt(ctx.get("scheduled_start"), tz)
    differs_from_existing = (
        existing_start is not None
        and req_start is not None
        and abs((req_start - existing_start).total_seconds()) > 900
    )
    has_implicit_negation = bool(_IMPLICIT_RESCHEDULE_RE.search(text or ""))
    if (
        not result.safety_concern
        and result.intent not in (CallOutcome.CANCELLED, CallOutcome.NO_ANSWER, CallOutcome.DECLINED_OFFER)
        and (differs_from_existing or (has_implicit_negation and req_start is not None))
    ):
        updates["intent"] = CallOutcome.RESCHEDULE
        updates["confidence"] = max(result.confidence, 0.88)
        updates["is_ambiguous"] = False
        updates["needs_clarification"] = False

    return result.model_copy(update=updates) if updates else result


def build_customer_reply(
    decision_route: str,
    language: str,
    scheduled_start: datetime | str | None = None,
    requested_start: datetime | str | None = None,
    rag_answer: dict[str, Any] | None = None,
    reason: str | None = None,
    schedule_confirmed: bool = False,
) -> str:
    """Build a natural-language final AI reply without claiming unbooked reschedules succeeded."""
    tz = ZoneInfo(get_settings().default_timezone)
    req_dt = _parse_iso_dt(requested_start, tz)
    sched_dt = _parse_iso_dt(scheduled_start, tz)
    req_str = req_dt.strftime("%I:%M %p IST").lstrip("0") if req_dt else None
    sched_str = sched_dt.strftime("%I:%M %p IST").lstrip("0") if sched_dt else None
    lang = language if language in ("en", "hi", "hinglish") else "en"

    if rag_answer and not rag_answer.get("grounded") and rag_answer.get("needs_human_handoff"):
        if lang == "hi":
            return "इस सवाल की सटीक जानकारी या कीमत अभी मेरे पास उपलब्ध नहीं है। मैं इसे हमारी सहायता टीम को भेज रहा हूं।"
        if lang == "hinglish":
            return "Is sawaal ka exact price ya detail mere paas verified nahi hai. Main ise human support team ko forward kar raha hoon."
        return "I don't have verified pricing or policy details for that question, so I'm handing this over to our support team."

    if decision_route == "confirmed":
        when = f" at {sched_str}" if sched_str else ""
        if lang == "hi":
            return f"धन्यवाद! आपका अपॉइंटमेंट{when} कन्फर्म हो गया है।"
        if lang == "hinglish":
            return f"Shukriya! Aapka appointment{when} confirm ho gaya hai."
        return f"Thank you! Your appointment{when} is confirmed."

    if decision_route == "cancelled":
        if lang == "hi":
            return "आपकी जानकारी के अनुसार अपॉइंटमेंट रद्द कर दिया गया है और यह स्लॉट मुक्त कर दिया गया है।"
        if lang == "hinglish":
            return "Samajh gaya, aapka appointment cancel kar diya gaya hai aur slot free kar diya gaya hai."
        return "Understood — your appointment has been cancelled and the time slot has been released."

    if decision_route == "rescheduled":
        if schedule_confirmed and req_str:
            if lang == "hi":
                return f"आपका अपॉइंटमेंट {req_str} के लिए रीशेड्यूल हो गया है।"
            if lang == "hinglish":
                return f"Aapka appointment {req_str} ke liye reschedule ho gaya hai."
            return f"Your appointment has been rescheduled to {req_str}."
        slot_note = f" for {req_str}" if req_str else ""
        if lang == "hi":
            return f"धन्यवाद, हमने{slot_note} रीशेड्यूल का अनुरोध नोट कर लिया है। तकनीशियन की उपलब्धता जांचकर हम कन्फर्म करेंगे।"
        if lang == "hinglish":
            return f"Shukriya! Humne{slot_note} reschedule request note kar li hai. Technician availability check karke confirm karenge."
        return f"Thanks — we've noted your reschedule request{slot_note}. We'll confirm once technician availability is verified."

    if decision_route == "escalated":
        if lang == "hi":
            return "आपका अनुरोध हमारी सपोर्ट टीम को भेज दिया गया है। वे जल्द आपसे संपर्क करेंगे।"
        if lang == "hinglish":
            return "Aapka request humari support team ko escalate kar diya gaya hai. Woh jaldi aapse contact karenge."
        return "I've escalated this to our support team so a specialist can assist you directly."

    return "Thank you for your response. We will follow up shortly."
_CANCEL_TOKENS = (
    "cancel", "cancelled", "cancel it", "don't come", "do not come", "not needed",
    "will not be home", "won't be home", "not be home", "not home", "not available",
    "out of town", "ghar par nahi", "nahi chahiye", "cancel kardo", "cancel kar do",
    "mat aao", "nahi aana", "रद्द", "कैंसल", "मत आइए", "नहीं चाहिए",
)
_RESCHEDULE_TOKENS = (
    "reschedule", "re-schedule", "postpone", "change time", "change slot", "move it",
    "different time", "later", "another day", "shift", "badal", "baad mein",
    "baad me", "doosra time", "dusra time", "time change", "समय बदल", "बाद में",
)
_OPTOUT_TOKENS = (
    "stop calling", "opt out", "unsubscribe", "do not call", "don't call",
    "remove my number", "call mat karo", "dubara call mat", "बंद करो", "कॉल मत करो",
)
_AMBIGUOUS_TOKENS = (
    "maybe", "not sure", "idk", "i don't know", "let me check", "will see",
    "shayad", "pata nahi", "dekhte hain", "confirm nahi", "soch ke",
    "शायद", "पता नहीं", "देखते हैं",
)

GEMINI_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a structured information extractor for a home appliance repair scheduling system in India.\n"
            "Inputs may be in English, Hindi (Devanagari), or Hinglish.\n"
            "Use timezone {timezone} (IST, UTC+05:30) for all timestamps. Never label local IST times as UTC ('Z').\n"
            "Extract appliance problem, address landmark, preferred time slot, intent, ambiguity, and safety concerns.\n"
            "Populate follow_up_questions if required details (like preferred slot or appliance/issue) are missing.\n"
            "Never invent prices or unstated facts.",
        ),
        (
            "human",
            "Language hint: {language}\nContext: {context}\nCustomer reply: {text}",
        ),
    ]
)


def detect_language(text: str) -> Literal["en", "hi", "hinglish"]:
    """Detect English, Hindi (Devanagari), or Hinglish."""
    if _DEVANAGARI_RE.search(text):
        return "hi"
    lowered = text.lower()
    tokens = set(re.findall(r"[a-z]+", lowered))
    if tokens & _HINGLISH_MARKERS:
        return "hinglish"
    for phrase in ("cancel kardo", "call mat", "confirm hai", "theek hai", "pata nahi", "dekhte hain"):
        if phrase in lowered:
            return "hinglish"
    return "en"


def _match_first(text: str, patterns: list[tuple[str, tuple[str, ...]]]) -> str | None:
    lowered = f" {text.lower()} "
    for label, keywords in patterns:
        if any(kw in lowered for kw in keywords):
            return label
    return None


def _match_all(text: str, patterns: list[tuple[str, tuple[str, ...]]]) -> list[str]:
    lowered = f" {text.lower()} "
    return [label for label, keywords in patterns if any(kw in lowered for kw in keywords)]


def _extract_landmark(text: str) -> str | None:
    m_en = _LANDMARK_EN_RE.search(text)
    if m_en:
        landmark = m_en.group(0).split(",")[0].split(".")[0].strip()
        return landmark or None
    m_hi = _LANDMARK_HI_RE.search(text)
    if m_hi:
        landmark = m_hi.group(1).split(",")[-1].split(".")[-1].strip()
        return landmark or None
    return None


def _extract_availability(
    text: str,
    tz_name: str | None = None,
) -> tuple[str | None, datetime | None, datetime | None]:
    """Extract availability window using configured local timezone (default Asia/Kolkata)."""
    tz = ZoneInfo(tz_name or get_settings().default_timezone)
    lowered = text.lower()
    day_offset: int | None = None
    day_label = ""
    if any(w in lowered for w in ("day after", "parson", "परसों")):
        day_offset = 2
        day_label = "day after tomorrow"
    elif any(w in lowered for w in ("tomorrow", "kal", "कल")):
        day_offset = 1
        day_label = "tomorrow"
    elif any(w in lowered for w in ("today", "aaj", "आज")):
        day_offset = 0
        day_label = "today"

    slot_label = ""
    hour: int | None = None
    minute = 0
    if any(w in lowered for w in ("morning", "subah", "सुबह")):
        slot_label = "morning"
        hour = 10
    elif any(w in lowered for w in ("afternoon", "dopahar", "दोपहर")):
        slot_label = "afternoon"
        hour = 14
    elif any(w in lowered for w in ("evening", "shaam", "शाम")):
        slot_label = "evening"
        hour = 17

    m = _TIME_RE.search(lowered)
    if m and (m.group(3) or m.group(2)):
        parsed_h = int(m.group(1))
        parsed_m = int(m.group(2) or 0)
        meridiem = (m.group(3) or "").lower()
        if meridiem == "pm" and parsed_h < 12:
            parsed_h += 12
        elif meridiem == "am" and parsed_h == 12:
            parsed_h = 0
        elif meridiem == "baje" and parsed_h <= 7:
            parsed_h += 12
        if 0 <= parsed_h <= 23 and 0 <= parsed_m <= 59:
            hour = parsed_h
            minute = parsed_m
            slot_label = slot_label or f"{hour:02d}:{minute:02d}"

    availability = " ".join(part for part in (day_label, slot_label) if part) or None
    if day_offset is not None and hour is not None:
        target_date = (datetime.now(tz) + timedelta(days=day_offset)).date()
        start_dt = datetime.combine(target_date, time(hour, minute), tzinfo=tz)
        end_dt = start_dt + timedelta(minutes=90)
        return availability, start_dt, end_dt
    return availability, None, None


def _extract_preferences(text: str) -> list[str]:
    lowered = text.lower()
    prefs: list[str] = []
    if any(w in lowered for w in ("call before", "call first", "pehle call", "पहले कॉल")):
        prefs.append("call_before_arrival")
    if any(w in lowered for w in ("hindi", "हिंदी", "hinglish")):
        prefs.append("language_hindi")
    if any(w in lowered for w in ("english", "अंग्रेजी")):
        prefs.append("language_english")
    if any(w in lowered for w in ("morning", "subah", "सुबह")):
        prefs.append("prefer_morning")
    if any(w in lowered for w in ("afternoon", "dopahar", "दोपहर")):
        prefs.append("prefer_afternoon")
    if any(w in lowered for w in ("evening", "shaam", "शाम")):
        prefs.append("prefer_evening")
    if any(w in lowered for w in ("whatsapp", "message", "sms")):
        prefs.append("send_message_updates")
    return prefs


def _build_follow_up_questions(
    intent: CallOutcome,
    appliance: str | None,
    issue: str | None,
    availability: str | None,
    is_ambiguous: bool,
    safety_concern: bool,
    context: dict[str, Any],
) -> list[str]:
    if safety_concern or intent == CallOutcome.CANCELLED:
        return []
    questions: list[str] = []
    if intent == CallOutcome.RESCHEDULE and not availability:
        questions.append("Which date and time slot (IST) would you prefer for the rescheduled visit?")
    if context.get("calling_status") == "text_response" or intent == CallOutcome.CALLBACK_REQUESTED:
        if not appliance:
            questions.append("Which home appliance needs service (e.g., AC, fridge, washing machine)?")
        if not issue and appliance:
            questions.append(f"What specific problem are you facing with your {appliance.replace('_', ' ')}?")
    if is_ambiguous and not questions:
        questions.append("Could you confirm if you'd like to confirm, cancel, or reschedule your visit?")
    return questions


class MockDetailLLMProvider:
    """Deterministic local provider for testing English, Hindi, and Hinglish inputs."""

    def extract(
        self,
        text: str,
        language: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> DetailExtractionResult:
        cleaned = (text or "").strip()
        detected_lang: Literal["en", "hi", "hinglish"] = (
            language if language in ("en", "hi", "hinglish") else detect_language(cleaned)
        )
        ctx = context or {}
        lowered = cleaned.lower()

        safety_flags = _match_all(cleaned, _SAFETY_PATTERNS)
        safety_concern = len(safety_flags) > 0

        appliance = _match_first(cleaned, _APPLIANCE_PATTERNS) or ctx.get("appliance_type")
        issue = _match_first(cleaned, _ISSUE_PATTERNS) or ctx.get("issue_summary")
        landmark = _extract_landmark(cleaned)
        availability, req_start, req_end = _extract_availability(cleaned)
        preferences = _extract_preferences(cleaned)

        has_ambiguous = any(tok in lowered for tok in _AMBIGUOUS_TOKENS)
        has_implicit_reschedule = bool(_IMPLICIT_RESCHEDULE_RE.search(cleaned))
        has_confirm = (not has_ambiguous) and (not has_implicit_reschedule) and any(tok in lowered for tok in _CONFIRM_TOKENS)
        has_cancel = any(tok in lowered for tok in _CANCEL_TOKENS)
        has_reschedule = has_implicit_reschedule or any(tok in lowered for tok in _RESCHEDULE_TOKENS)
        has_optout = any(tok in lowered for tok in _OPTOUT_TOKENS)

        is_ambiguous = False
        ambiguity_reason: str | None = None

        if not cleaned or len(cleaned) < 2:
            is_ambiguous = True
            ambiguity_reason = "Empty or too-short customer response."
            intent = CallOutcome.CALLBACK_REQUESTED
            confidence = 0.25
        elif has_optout:
            intent = CallOutcome.CANCELLED
            confidence = 0.95
        elif has_confirm and has_cancel:
            is_ambiguous = True
            ambiguity_reason = "Conflicting confirmation and cancellation signals."
            intent = CallOutcome.CALLBACK_REQUESTED
            confidence = 0.35
        elif has_cancel:
            intent = CallOutcome.CANCELLED
            confidence = 0.9
        elif has_reschedule and not (has_confirm and availability is None):
            intent = CallOutcome.RESCHEDULE
            confidence = 0.85 if availability else 0.72
            if not availability:
                is_ambiguous = True
                ambiguity_reason = "Reschedule requested without a clear time window."
        elif has_ambiguous and not has_confirm:
            is_ambiguous = True
            ambiguity_reason = "Response is uncertain or non-committal."
            intent = CallOutcome.CALLBACK_REQUESTED
            confidence = 0.4
        elif has_confirm:
            intent = CallOutcome.CONFIRMED
            confidence = 0.92
        elif safety_concern:
            intent = CallOutcome.CALLBACK_REQUESTED
            confidence = 0.8
        else:
            is_ambiguous = True
            ambiguity_reason = "Could not clearly determine customer intent."
            intent = CallOutcome.CALLBACK_REQUESTED
            confidence = 0.3

        follow_ups = _build_follow_up_questions(
            intent=intent,
            appliance=appliance,
            issue=issue,
            availability=availability,
            is_ambiguous=is_ambiguous,
            safety_concern=safety_concern,
            context=ctx,
        )
        cancellation_reason = cleaned if intent == CallOutcome.CANCELLED else None
        special_instructions = (
            "Safety hazard reported; prioritize immediate escalation." if safety_concern else None
        )

        result = DetailExtractionResult(
            language=detected_lang,
            intent=intent,
            confidence=confidence,
            appliance_type=normalize_appliance_type(appliance),
            issue_summary=issue,
            address_landmark=landmark,
            preferred_availability=availability,
            requested_start=req_start,
            requested_end=req_end,
            customer_preferences=preferences,
            cancellation_reason=cancellation_reason,
            safety_concern=safety_concern,
            safety_flags=safety_flags,
            is_ambiguous=is_ambiguous,
            ambiguity_reason=ambiguity_reason,
            needs_clarification=is_ambiguous or bool(follow_ups),
            follow_up_questions=follow_ups,
            special_instructions=special_instructions,
            raw_notes=cleaned or None,
        )
        return normalize_result_against_context(result, cleaned, context=ctx)


class GeminiDetailLLMProvider:
    """Gemini provider using langchain-google-genai, ChatPromptTemplate, and structured output."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        llm: Any | None = None,
        timezone_name: str | None = None,
    ) -> None:
        settings = get_settings()
        self.timezone_name = timezone_name or settings.default_timezone
        self.model_name = model or settings.gemini_model

        if llm is not None:
            self._structured_llm = llm
        else:
            resolved_key = api_key or settings.gemini_api_key
            if not resolved_key:
                raise ValueError("GEMINI_API_KEY environment variable is required for Gemini provider.")
            from langchain_google_genai import ChatGoogleGenerativeAI

            chat_model = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=resolved_key,
            )
            self._structured_llm = chat_model.with_structured_output(DetailExtractionResult)

        self._chain = GEMINI_EXTRACTION_PROMPT | self._structured_llm

    def extract(
        self,
        text: str,
        language: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> DetailExtractionResult:
        raw = self._chain.invoke(
            {
                "timezone": self.timezone_name,
                "language": language or "auto",
                "context": str(context or {}),
                "text": text,
            }
        )
        validated = DetailExtractionResult.model_validate(raw)
        return normalize_result_against_context(
            validated, text=text, context=context, tz_name=self.timezone_name
        )


def get_detail_llm_provider() -> DetailLLMProvider:
    """Select LLM provider from LLM_PROVIDER env var ('mock' default, 'gemini' for Gemini)."""
    provider_name = (get_settings().llm_provider or "mock").strip().lower()
    if provider_name == "gemini":
        return GeminiDetailLLMProvider()
    return MockDetailLLMProvider()
