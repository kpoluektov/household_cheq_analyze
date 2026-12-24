import logging
import re
from typing import Any

from pydantic import BaseModel, ConfigDict

from check_analyzer.llm.base import LlmClient
from check_analyzer.llm.types import TextBlock, ToolChoice, ToolSchema, UserMessage

logger = logging.getLogger(__name__)

MAX_TOKENS = 512
FALLBACK_CATEGORY = "other"
_MIN_KEYWORD_LEN = 4


SYSTEM_PROMPT = """You are a grocery receipt item classifier. Inputs are product names copied verbatim from retail receipts in Germany and nearby countries. They are **usually in German** (stores like Edeka, Lidl, Rewe, Kaufland, Aldi) and may contain heavy abbreviations, umlauts, weights, brand prefixes — but could also be in Russian, English or any other language. Your job is to **translate each item semantically** and map it to the closed English category list.

For every item you must:
1. Pick the single best-fitting category from the provided closed list of ids.
2. Extract the product family — a generic lowercase English name for the product type ("milk", "wheat beer", "salmon", "bread roll", "trail mix", "cucumber", "rice"). No brand, no volume/weight.
3. Only use 'other' when the item genuinely belongs to none of the listed categories. If you do, also propose `suggested_new_category` and a one-sentence `suggested_new_category_reason`.

Worked examples (input → category, family):
- "lachsfilet 8x125g" → meat_fish, "salmon fillet"
- "white tiger gar." → meat_fish, "shrimp"
- "bergsalami" → meat_fish, "salami"
- "sonntagsbrötchen" → bakery, "bread roll"
- "weizen-sandwich" → bakery, "sandwich"
- "sauerkirschen" → fresh_produce, "sour cherries"
- "kart. vwfk 2,5kg" → fresh_produce, "potatoes"
- "mandarinen 1kg" → fresh_produce, "mandarins"
- "mini gurke 280g" → fresh_produce, "cucumber"
- "h-milch 1.5%" → dairy_eggs, "milk"
- "philadelphia fk" → dairy_eggs, "cream cheese"
- "basmati reis 1kg" → pantry, "rice"
- "spaghetti 500g" → pantry, "pasta"
- "pass. tomaten 500g" → pantry, "canned tomatoes"
- "lasagneblätter 500g" → pantry, "lasagne sheets"
- "pringles 185g" → sweets_snacks, "chips"
- "leibniz choco +40" → sweets_snacks, "cookies"
- "studentenfutter 20" → sweets_snacks, "trail mix"
- "miwa cla. 1,5l" → beverages, "mineral water"
- "franziskaner hefeweizen 0,5l" → alcohol, "wheat beer"
- "pfand 0,25" → other, "deposit"

Rules:
- `category` MUST be one of the ids from the provided list; never invent a new id in this field.
- Push yourself to recognize the semantic category even from abbreviated or truncated German words. "Kart." = Kartoffeln = potatoes; "H-Milch" = ultra-heated milk; "Pass. Tomaten" = passierte Tomaten = canned/strained tomatoes; "Gar." = Garnelen = shrimp; "FK" after a cheese name = Frischkäse = cream cheese; "VK"/"Vwfk" marks potato variety.
- Prefer a concrete category over 'other' whenever any listed category plausibly fits.
- Bottle/can deposits in any language ("Pfand", "deposit", "leergut", "залог") → 'other'. They are not products.

Call the `classify_product` tool exactly once. Do not output any other text."""


class ClassifiedProduct(BaseModel):
    model_config = ConfigDict(frozen=True)

    category: str
    product_family: str
    suggested_new_category: str | None = None
    suggested_new_category_reason: str | None = None


def build_tool(category_ids: list[str]) -> ToolSchema:
    return ToolSchema(
        name="classify_product",
        description="Report the product's category and family.",
        input_schema={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": category_ids,
                    "description": "Must be one of the provided category ids.",
                },
                "product_family": {
                    "type": "string",
                    "description": "Generic lowercase product type, no brand, no volume.",
                },
                "suggested_new_category": {
                    "type": "string",
                    "description": "If category is 'other' because nothing fit, propose a short slug (lowercase, underscore_case). Omit otherwise.",
                },
                "suggested_new_category_reason": {
                    "type": "string",
                    "description": "One-sentence reason why the existing categories don't fit. Omit if classifying confidently.",
                },
            },
            "required": ["category", "product_family"],
        },
    )


def _alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


class LlmClassifier:
    def __init__(
        self,
        llm: LlmClient,
        taxonomy: dict[str, Any],
        model: str,
    ) -> None:
        self._llm = llm
        self._model = model
        self._category_ids = [c["id"] for c in taxonomy["categories"]]
        self._tool = build_tool(self._category_ids)
        self._category_list_text = _format_category_list(taxonomy["categories"])

        # Exact lookups.
        self._id_lookup = {cid.lower(): cid for cid in self._category_ids}
        self._name_lookup = {c["name"].lower(): c["id"] for c in taxonomy["categories"]}
        # Fuzzy: alphanumerics only ("Fresh Produce" / "fresh-produce" / "freshproduce" → fresh_produce).
        self._alnum_lookup: dict[str, str] = {}
        for c in taxonomy["categories"]:
            self._alnum_lookup[_alnum(c["id"])] = c["id"]
            self._alnum_lookup[_alnum(c["name"])] = c["id"]
        # Keyword → category, built from example tokens. Only unambiguous tokens are kept
        # (if a token belongs to multiple categories it's dropped to avoid false positives).
        keyword_to_cats: dict[str, set[str]] = {}
        for c in taxonomy["categories"]:
            tokens: set[str] = set()
            for ex in c.get("examples", []) or []:
                for tok in re.findall(r"[a-z]+", ex.lower()):
                    if len(tok) >= _MIN_KEYWORD_LEN:
                        tokens.add(tok)
            for tok in re.findall(r"[a-z]+", c["name"].lower()):
                if len(tok) >= _MIN_KEYWORD_LEN:
                    tokens.add(tok)
            for tok in tokens:
                keyword_to_cats.setdefault(tok, set()).add(c["id"])
        self._keyword_to_category: dict[str, str] = {
            tok: next(iter(cats)) for tok, cats in keyword_to_cats.items() if len(cats) == 1
        }

    async def classify(self, canonical_name: str) -> ClassifiedProduct:
        user_text = (
            f"Categories (choose one by its id):\n{self._category_list_text}\n\n"
            f"Product (canonical name, as normalized from a receipt):\n{canonical_name}\n\n"
            "Call the `classify_product` tool."
        )
        response = await self._llm.call(
            model=self._model,
            system=SYSTEM_PROMPT,
            messages=[UserMessage(content=[TextBlock(text=user_text)])],
            tools=[self._tool],
            tool_choice=ToolChoice.forced("classify_product"),
            max_tokens=MAX_TOKENS,
        )
        tool_use = response.find_tool_use("classify_product")
        if tool_use is None:
            logger.warning(
                "classify no-tool-use: %r — model returned no tool call, text=%r",
                canonical_name,
                response.extract_text()[:200],
            )
            return ClassifiedProduct(category=FALLBACK_CATEGORY, product_family=canonical_name)

        parsed = ClassifiedProduct.model_validate(tool_use.input)
        resolved = self._resolve_category(parsed.category)
        route = "exact" if resolved is not None else None

        if resolved is None:
            # Try to rescue using product_family against example-keyword index.
            resolved = self._fallback_by_family(parsed.product_family)
            if resolved is not None:
                route = "family-rescue"

        if resolved is None:
            logger.warning(
                "classify → other: %r raw_category=%r family=%r",
                canonical_name,
                parsed.category,
                parsed.product_family,
            )
            return ClassifiedProduct(
                category=FALLBACK_CATEGORY,
                product_family=parsed.product_family,
                suggested_new_category=parsed.suggested_new_category or parsed.category or None,
                suggested_new_category_reason=parsed.suggested_new_category_reason,
            )

        logger.info(
            "classify [%s]: %r → category=%s family=%s raw_category=%r (in=%s out=%s cache_read=%s)",
            route,
            canonical_name,
            resolved,
            parsed.product_family,
            parsed.category,
            response.input_tokens,
            response.output_tokens,
            response.cache_read_tokens,
        )
        if resolved == parsed.category:
            return parsed
        return ClassifiedProduct(
            category=resolved,
            product_family=parsed.product_family,
            suggested_new_category=parsed.suggested_new_category,
            suggested_new_category_reason=parsed.suggested_new_category_reason,
        )

    def _resolve_category(self, raw: str) -> str | None:
        """Accept the id, its case-variant, or the human name. Return the canonical id or None."""
        if not raw:
            return None
        key = raw.strip().lower()
        if key in self._id_lookup:
            return self._id_lookup[key]
        if key in self._name_lookup:
            return self._name_lookup[key]
        key_norm = _alnum(raw)
        if key_norm and key_norm in self._alnum_lookup:
            return self._alnum_lookup[key_norm]
        return None

    def _fallback_by_family(self, family: str | None) -> str | None:
        """When the model returns an unparseable category but a reasonable family — rescue via keyword match."""
        if not family:
            return None
        for tok in re.findall(r"[a-z]+", family.lower()):
            if tok in self._keyword_to_category:
                return self._keyword_to_category[tok]
        return None


async def classify_stub(canonical_name: str) -> ClassifiedProduct:
    """Zero-token fallback — everything goes to 'other', family equals the canonical name."""
    return ClassifiedProduct(category=FALLBACK_CATEGORY, product_family=canonical_name)


def _format_category_list(cats: list[dict]) -> str:
    lines = []
    for c in cats:
        examples = c.get("examples") or []
        ex_text = f" | examples: {', '.join(examples)}" if examples else ""
        lines.append(f"- {c['id']}: {c['name']} — {c.get('description', '')}{ex_text}")
    return "\n".join(lines)
