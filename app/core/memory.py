"""Conversation history compaction and durable customer-fact extraction."""
from __future__ import annotations

import re
from typing import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

_FACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r'\b(?:prefer|use|contact me via|reach me by)\s+(email|phone|sms|text)\b', re.I),
     'Preferred contact channel: {0}.'),
    (re.compile(r'(?:邮箱联系|邮件联系|用邮箱|发邮件)'), 'Prefers email contact.'),
    (re.compile(r'(?:电话联系|手机联系|打电话)'), 'Prefers phone contact.'),
    (re.compile(r'\b(?:express shipping|expedited shipping|overnight)\b|(?:加急|顺丰|特快)', re.I),
     'Prefers express shipping when available.'),
    (re.compile(r'\b(?:paperless|electronic invoice|e-receipt)\b|(?:电子发票|无纸化)', re.I),
     'Prefers paperless receipts / electronic invoices.'),
    (re.compile(r'\b(SKU-\d{3,6})\b', re.I), 'Inquired about product {0}.'),
]


def extract_durable_facts(text: str) -> list[str]:
    """Deterministically extract low-noise customer preferences or product anchors."""
    if not text or not text.strip():
        return []
    facts: list[str] = []
    for pattern, template in _FACT_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        if match.groups():
            raw = match.group(1)
            value = raw.upper() if raw.upper().startswith('SKU-') else raw.lower()
            fact = template.format(value)
        else:
            fact = template
        if fact not in facts:
            facts.append(fact)
    return facts


def compact_history(messages: Sequence[BaseMessage], limit: int = 8) -> tuple[list[BaseMessage], str]:
    """Keep the most recent `limit` Human/AI messages and summarize older turns."""
    clean = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    if len(clean) <= limit:
        return clean, ''
    older = clean[:-limit]
    recent = clean[-limit:]
    snippets: list[str] = []
    for msg in older[-6:]:
        role = 'Customer' if isinstance(msg, HumanMessage) else 'Agent'
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        compact = ' '.join(content.split())
        if len(compact) > 120:
            compact = compact[:117] + '...'
        snippets.append(f'{role}: {compact}')
    summary = (
        f'Summary of {len(older)} earlier messages (condensed to keep context bounded): '
        + ' | '.join(snippets)
    )
    return recent, summary
