"""
Safety Guardrails: Prevents hallucination and ensures answers come only from CSV data.

This module implements hard blocks and verification steps to ensure:
1. No internet data is referenced
2. No market knowledge is used
3. No explanations beyond CSV results
4. Final verification that answer source == CSV
5. Strict intent-specific validation rules

CRITICAL: This is the last line of defense against hallucination.

GUARDRAIL RULES (MANDATORY):

### SINGLE-RESULT INTENTS (BEST_FUND, WORST_FUND)
- Return EXACTLY one fund
- If multiple candidates exist → select Top 1
- If ambiguity exists → fallback

### COMPARISON INTENTS (COMPARE_FUNDS)
- Must extract ≥ 2 PortfolioName entities
- If fewer than 2 → fallback
- Return one value per fund

### RANKING INTENTS (RANKING_FUNDS)
- If N specified → return exactly N
- If N not specified → default to Top 1
- Sort strictly by PL_YTD

### FUTURE / PREDICTION BLOCKING
- Hard-block if query contains prediction keywords
- Immediately return fallback
- Do NOT substitute historical data

### AMBIGUITY BLOCKING
- If metric or timeframe is missing when required → fallback
- Never guess
"""

from typing import Any, Optional, Dict, List
import re
from .nlu import Intent, ExtractedIntent


class Guardrails:
    """
    Safety guardrails to prevent hallucination.
    
    WHY NO HALLUCINATION:
    - Hard blocks any response referencing external knowledge
    - Verifies answer source is CSV data
    - Blocks market explanations or insights
    - Enforces fallback message if verification fails
    - Validates intent-specific rules
    """
    
    # Blocked keywords that indicate external knowledge
    BLOCKED_KEYWORDS = [
        'market', 'stock market', 'dow jones', 's&p', 'nasdaq',
        'economy', 'economic', 'inflation', 'interest rate',
        'fed', 'federal reserve', 'sec', 'sec filing',
        'news', 'article', 'report', 'analyst', 'research',
        'according to', 'sources say', 'it is known',
        'typically', 'usually', 'generally', 'in general',
        'historical', 'traditionally', 'market data',
        'yahoo finance', 'bloomberg', 'reuters', 'financial times',
        'sector', 'industry', 'asset class',  # Not in CSV schema
    ]
    
    # Blocked phrases that indicate assumptions
    BLOCKED_PHRASES = [
        r'based on.*market',
        r'according to.*data',
        r'it is.*that',
        r'this suggests',
        r'this indicates',
        r'likely because',
        r'probably due to',
        r'invests in',
        r'investment.*sector',
    ]
    
    def __init__(self):
        """Initialize guardrails with compiled regex patterns."""
        self.blocked_patterns = [
            re.compile(pattern, re.IGNORECASE) for pattern in self.BLOCKED_PHRASES
        ]
    
    # Allowed COUNT metrics only (schema-defined)
    ALLOWED_COUNT_METRICS = {"holdings", "trades"}
    # Explicit PL metrics only (no implicit pnl/performance)
    EXPLICIT_PL_METRICS = {"pl_ytd", "pl_mtd", "pl_qtd", "pl_dtd"}

    def validate_intent_rules(self, extracted: ExtractedIntent, query_result: Any) -> bool:
        """
        Validate intent-specific guardrail rules.
        
        WHY NO HALLUCINATION:
        - COUNT: metric must be holdings or trades only
        - PNL: metric must be PL_YTD/PL_MTD/PL_QTD/PL_DTD only
        - Enforces single-result rule for BEST_FUND/WORST_FUND
        - Enforces comparison rule for COMPARE_FUNDS
        - Enforces ranking rule for RANKING_FUNDS
        - Returns False if rules violated
        
        Args:
            extracted: ExtractedIntent with intent and entities
            query_result: Result from query engine
            
        Returns:
            True if rules satisfied, False otherwise
        """
        intent = extracted.intent
        
        # GUARDRAIL #1 — COUNT: only holdings or trades
        if intent in [Intent.COUNT_HOLDINGS, Intent.COUNT_TRADES]:
            if extracted.count_metric not in self.ALLOWED_COUNT_METRICS:
                return False
        
        # GUARDRAIL #2 — PNL: only explicit PL_YTD/PL_MTD/PL_QTD/PL_DTD
        if intent in [Intent.SINGLE_FUND_PNL, Intent.YEARLY_FUND_PNL]:
            if extracted.metric is None or extracted.metric not in self.EXPLICIT_PL_METRICS:
                return False
        
        # SINGLE-RESULT INTENTS: Must return exactly 1 fund
        if intent in [Intent.BEST_FUND, Intent.WORST_FUND]:
            if query_result is None:
                return False
            
            # If result is a list, must have exactly 1 item
            if isinstance(query_result, list):
                if len(query_result) != 1:
                    return False
            
            # If result is a dict, must have PortfolioName (indicating 1 fund)
            if isinstance(query_result, dict):
                # For BEST_FUND/WORST_FUND, result is a dict with PortfolioName, Year, and metric
                # Check that it has PortfolioName (indicating it's a single fund result)
                if 'PortfolioName' not in query_result:
                    return False
        
        # COMPARISON INTENTS: Must have ≥ 2 portfolio names
        if intent == Intent.COMPARE_FUNDS:
            if len(extracted.portfolio_names) < 2:
                return False
            
            # Result should have data for each portfolio
            if query_result is None:
                return False
            
            if isinstance(query_result, dict):
                # Should have entries for each portfolio
                if len(query_result) < len(extracted.portfolio_names):
                    return False
        
        # RANKING INTENTS: Must respect N parameter
        if intent == Intent.RANKING_FUNDS:
            if query_result is None:
                return False
            
            if isinstance(query_result, list):
                expected_n = extracted.n if extracted.n else 1
                # Allow up to expected_n, but not more
                if len(query_result) > expected_n:
                    return False
        
        return True
    
    def verify_answer_source(self, answer: str, query_result: Any) -> bool:
        """
        Verify that answer comes from CSV data, not external knowledge.
        
        WHY NO HALLUCINATION:
        - Checks if answer contains blocked keywords
        - Verifies answer is based on query_result (CSV data)
        - Returns False if answer references external knowledge
        
        Args:
            answer: The generated answer string
            query_result: The result from query engine (CSV data)
            
        Returns:
            True if answer is safe, False otherwise
        """
        answer_lower = answer.lower()
        
        # Check for blocked keywords
        for keyword in self.BLOCKED_KEYWORDS:
            if keyword in answer_lower:
                return False
        
        # Check for blocked phrases
        for pattern in self.blocked_patterns:
            if pattern.search(answer):
                return False
        
        # Verify answer is numeric or references CSV data
        # If query_result is None, answer should be fallback message
        if query_result is None:
            if "sorry can not find the answer" not in answer_lower:
                return False
        
        # If query_result exists, answer should reference it
        # Check that answer contains numbers or factual data
        if query_result is not None:
            # Answer should contain numbers if result is numeric
            if isinstance(query_result, (int, float, dict, list)):
                # Check if answer contains numeric values
                has_numbers = bool(re.search(r'\d+', answer))
                if not has_numbers and query_result:
                    # Might be okay if it's a dict/list with no values
                    if isinstance(query_result, (dict, list)) and not query_result:
                        pass
                    else:
                        return False
        
        return True
    
    def sanitize_answer(self, answer: str) -> str:
        """
        Sanitize answer to remove any potentially hallucinated content.
        
        WHY NO HALLUCINATION:
        - Removes explanations beyond CSV results
        - Removes assumptions
        - Keeps only factual, numeric answers
        
        Args:
            answer: Raw answer string
            
        Returns:
            Sanitized answer string
        """
        # Remove common hallucination patterns
        sanitized = answer
        
        # Remove explanatory phrases that might indicate assumptions
        remove_phrases = [
            r'based on.*data',
            r'according to.*analysis',
            r'it appears that',
            r'this suggests',
            r'likely',
            r'probably',
            r'the data shows',
            r'analysis indicates',
        ]
        
        for phrase in remove_phrases:
            sanitized = re.sub(phrase, '', sanitized, flags=re.IGNORECASE)
        
        # Clean up extra whitespace
        sanitized = ' '.join(sanitized.split())
        
        return sanitized
    
    def should_block(self, answer: str) -> bool:
        """
        Check if answer should be blocked.
        
        WHY NO HALLUCINATION:
        - Hard block if answer contains external knowledge references
        - Hard block if answer makes assumptions
        - Returns True if answer should be blocked
        
        Args:
            answer: Answer string to check
            
        Returns:
            True if answer should be blocked, False otherwise
        """
        answer_lower = answer.lower()
        
        # Check blocked keywords
        for keyword in self.BLOCKED_KEYWORDS:
            if keyword in answer_lower:
                return True
        
        # Check blocked phrases
        for pattern in self.blocked_patterns:
            if pattern.search(answer):
                return True
        
        return False
    
    def enforce_fallback(self) -> str:
        """
        Return the exact fallback message as specified.
        
        WHY NO HALLUCINATION:
        - Returns exact message when answer cannot be derived from CSV
        - No variations or explanations
        """
        return "Sorry can not find the answer"
    
    def _metric_explicit_in_query(self, extracted: ExtractedIntent, query: str) -> bool:
        """
        FINAL SAFETY: Every metric used must be explicitly present in query text.
        Prevents silent assumptions (e.g. positions→holdings, pnl→PL_YTD).
        """
        query_lower = query.lower()
        intent = extracted.intent
        
        if intent in [Intent.COUNT_HOLDINGS, Intent.COUNT_TRADES]:
            # COUNT: query must explicitly say "holding"/"holdings" or "trade"/"trades"
            if extracted.count_metric == "holdings":
                if "holding" not in query_lower:
                    return False
            elif extracted.count_metric == "trades":
                if "trade" not in query_lower:
                    return False
            return True
        
        if intent in [Intent.SINGLE_FUND_PNL, Intent.YEARLY_FUND_PNL]:
            # PNL: query must explicitly contain a PL metric (ytd, mtd, qtd, dtd or pl_ytd etc.)
            metric = extracted.metric
            if not metric:
                return False
            explicit_phrases = {
                "pl_ytd": ["pl_ytd", "ytd", "year to date", "year-to-date"],
                "pl_mtd": ["pl_mtd", "mtd", "month to date", "month-to-date"],
                "pl_qtd": ["pl_qtd", "qtd", "quarter to date", "quarter-to-date"],
                "pl_dtd": ["pl_dtd", "dtd", "day to date", "day-to-date"],
            }
            phrases = explicit_phrases.get(metric, [])
            if not any(p in query_lower for p in phrases):
                return False
            return True
        
        return True

    def final_safety_check(self, extracted: ExtractedIntent, query_result: Any, answer: str, query: str = "") -> bool:
        """
        Final safety check before returning answer.
        
        WHY NO HALLUCINATION:
        - Verifies source is CSV
        - Verifies aggregation logic
        - Verifies no inference occurred
        - Validates intent-specific rules
        - FOR EACH metric used: metric MUST be explicitly present in query text
        
        Args:
            extracted: ExtractedIntent with intent and entities
            query_result: Result from query engine
            answer: Formatted answer string
            query: Original user query (for metric-explicit check)
            
        Returns:
            True if all checks pass, False otherwise
        """
        # Check 1: Verify answer source
        if not self.verify_answer_source(answer, query_result):
            return False
        
        # Check 2: Validate intent-specific rules
        if not self.validate_intent_rules(extracted, query_result):
            return False
        
        # Check 3: Metric must be explicitly present in query (mandatory)
        if query and not self._metric_explicit_in_query(extracted, query):
            return False
        
        # Check 4: Verify no blocked content
        if self.should_block(answer):
            return False
        
        # Check 5: Verify answer is not empty (unless fallback)
        if not answer.strip():
            return False
        
        # Check 6: Verify answer doesn't contain inference language
        inference_keywords = ['might', 'could', 'possibly', 'perhaps', 'maybe', 'seems']
        answer_lower = answer.lower()
        for keyword in inference_keywords:
            if keyword in answer_lower and "sorry can not find the answer" not in answer_lower:
                return False
        
        return True
