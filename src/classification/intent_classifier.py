"""
IntentForge — Conversational Intent Classification System
Hierarchical intent classifier with slot filling and context tracking.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

logger = logging.getLogger("IntentForge.Classifier")


@dataclass
class IntentResult:
    domain: str
    intent: str
    sub_intent: Optional[str] = None
    confidence: float = 0.0
    slots: dict = field(default_factory=dict)
    is_ood: bool = False  # Out-of-domain


@dataclass
class DialogueState:
    session_id: str
    turns: list[dict] = field(default_factory=list)
    current_domain: Optional[str] = None
    current_intent: Optional[str] = None
    slots: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)


class HierarchicalIntentClassifier:
    """Multi-level intent classification: Domain → Intent → Sub-intent."""

    INTENT_TAXONOMY = {
        "travel": {
            "book_flight": ["one_way", "round_trip", "multi_city"],
            "book_hotel": ["search", "reserve", "cancel"],
            "car_rental": ["search", "reserve", "cancel"],
            "travel_info": ["visa", "weather", "currency"],
        },
        "finance": {
            "transfer_money": ["internal", "external", "international"],
            "check_balance": ["checking", "savings", "credit"],
            "pay_bill": ["utility", "credit_card", "subscription"],
            "investment": ["buy", "sell", "portfolio"],
        },
        "support": {
            "complaint": ["product", "service", "billing"],
            "inquiry": ["status", "pricing", "features"],
            "feedback": ["positive", "negative", "suggestion"],
            "technical": ["bug_report", "how_to", "account"],
        },
        "shopping": {
            "search_product": ["by_category", "by_brand", "by_price"],
            "order": ["place", "track", "cancel", "return"],
            "recommendation": ["similar", "popular", "personalized"],
        },
    }

    SLOT_PATTERNS = {
        "date": r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:today|tomorrow|yesterday|next\s+\w+|last\s+\w+|\w+day))\b',
        "time": r'\b(\d{1,2}:\d{2}\s*(?:am|pm)?)\b',
        "amount": r'\$?(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:dollars?|usd|eur|gbp)?',
        "location": r'\b(?:from|to|in|at)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
        "email": r'[\w.+-]+@[\w-]+\.[\w.-]+',
        "phone": r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        "person_name": r'\b(?:for|with|to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)',
        "number": r'\b(\d+)\b',
    }

    def __init__(self):
        self.model = None
        self._keyword_map = self._build_keyword_map()

    def classify(self, text: str, context: Optional[DialogueState] = None) -> IntentResult:
        """Classify intent with slot filling."""
        # Try transformer-based classification first
        if self.model:
            return self._model_classify(text, context)

        # Fallback: keyword-based classification
        return self._keyword_classify(text, context)

    def _keyword_classify(self, text: str, context: Optional[DialogueState] = None) -> IntentResult:
        """Keyword-based intent classification."""
        text_lower = text.lower()
        best_domain = None
        best_intent = None
        best_score = 0

        for domain, intents in self._keyword_map.items():
            for intent, keywords in intents.items():
                score = sum(1 for kw in keywords if kw in text_lower)
                if score > best_score:
                    best_score = score
                    best_domain = domain
                    best_intent = intent

        # Use context for disambiguation
        if context and best_score < 2:
            if context.current_domain:
                best_domain = best_domain or context.current_domain
            if context.current_intent:
                best_intent = best_intent or context.current_intent

        # Extract slots
        slots = self._extract_slots(text)

        # OOD detection
        is_ood = best_score == 0

        confidence = min(best_score / 5, 1.0) if best_score > 0 else 0.0

        return IntentResult(
            domain=best_domain or "unknown",
            intent=best_intent or "unknown",
            confidence=confidence,
            slots=slots,
            is_ood=is_ood,
        )

    def _extract_slots(self, text: str) -> dict:
        """Extract named slots from text."""
        slots = {}
        for slot_type, pattern in self.SLOT_PATTERNS.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                slots[slot_type] = matches[0] if len(matches) == 1 else matches
        return slots

    def _build_keyword_map(self) -> dict:
        """Build keyword map for intent classification."""
        return {
            "travel": {
                "book_flight": ["flight", "fly", "airline", "airport", "plane", "travel", "trip"],
                "book_hotel": ["hotel", "room", "stay", "accommodation", "resort", "lodge"],
                "car_rental": ["car", "rental", "rent", "vehicle", "drive"],
                "travel_info": ["visa", "passport", "weather", "currency", "exchange"],
            },
            "finance": {
                "transfer_money": ["transfer", "send money", "wire", "payment", "pay"],
                "check_balance": ["balance", "account", "how much", "funds", "available"],
                "pay_bill": ["bill", "payment", "due", "invoice", "utility"],
                "investment": ["invest", "stock", "portfolio", "buy shares", "sell shares"],
            },
            "support": {
                "complaint": ["complaint", "issue", "problem", "broken", "not working", "disappointed"],
                "inquiry": ["question", "how", "what", "when", "where", "status", "info"],
                "feedback": ["feedback", "suggestion", "improve", "great", "love", "hate"],
                "technical": ["error", "bug", "crash", "reset", "password", "login", "access"],
            },
            "shopping": {
                "search_product": ["find", "search", "looking for", "show me", "browse"],
                "order": ["order", "buy", "purchase", "cart", "track", "delivery", "return"],
                "recommendation": ["recommend", "suggest", "similar", "popular", "best"],
            },
        }

    def _model_classify(self, text: str, context: Optional[DialogueState] = None) -> IntentResult:
        """Transformer-based intent classification."""
        # Would use fine-tuned BERT/DistilBERT
        return self._keyword_classify(text, context)


class FewShotIntentLearner:
    """Learn new intents from just a few examples using sentence embeddings."""

    def __init__(self):
        self.intent_examples: dict[str, list[str]] = {}
        self.embedder = None

    def add_intent(self, intent_name: str, examples: list[str]):
        """Add a new intent with examples (minimum 3)."""
        if len(examples) < 3:
            raise ValueError(f"Need at least 3 examples, got {len(examples)}")
        self.intent_examples[intent_name] = examples
        logger.info(f"Added intent '{intent_name}' with {len(examples)} examples")

    def classify(self, text: str, threshold: float = 0.6) -> Optional[dict]:
        """Classify text against few-shot intents."""
        if not self.intent_examples:
            return None

        try:
            from sentence_transformers import SentenceTransformer, util
            if not self.embedder:
                self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

            query_emb = self.embedder.encode(text, convert_to_tensor=True)
            best_intent = None
            best_score = 0.0

            for intent, examples in self.intent_examples.items():
                example_embs = self.embedder.encode(examples, convert_to_tensor=True)
                scores = util.cos_sim(query_emb, example_embs)
                max_score = float(scores.max())

                if max_score > best_score:
                    best_score = max_score
                    best_intent = intent

            if best_score >= threshold:
                return {"intent": best_intent, "confidence": best_score}

        except ImportError:
            logger.warning("sentence-transformers not available for few-shot")

        return None


class OutOfDomainDetector:
    """Detects when user queries fall outside supported domains."""

    def __init__(self, confidence_threshold: float = 0.3):
        self.threshold = confidence_threshold

    def is_ood(self, intent_result: IntentResult) -> bool:
        """Check if the result is out-of-domain."""
        if intent_result.confidence < self.threshold:
            return True
        if intent_result.domain == "unknown":
            return True
        return False

    def get_suggestion(self, text: str) -> str:
        """Suggest what the user might mean."""
        return (
            "I'm not sure I understand your request. "
            "I can help with: travel bookings, financial transactions, "
            "customer support, and product shopping. "
            "Could you rephrase your question?"
        )
